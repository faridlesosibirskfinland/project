#!/usr/bin/env python3
"""Offline ctypes/cleanup controls. These DO NOT establish native Windows acceptance.

No process is launched. The fake kernel checks actual ctypes parameter
conversions, STARTUPINFOEX layout, creation flags, job-list lifetime/order,
and cleanup on the API failure paths used by WindowsChild.
"""

from __future__ import annotations

import ctypes as c
import gc
import io
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import pilot_queue as queue


class Function:
    def __init__(self, kernel, name):
        self.kernel, self.name = kernel, name
        self.argtypes = None
        self.restype = None

    def __call__(self, *args):
        self.kernel.calls.append(self.name)
        if self.argtypes is not None:
            assert len(args) == len(self.argtypes)
            for kind, value in zip(self.argtypes, args):
                kind.from_param(value)
        return getattr(self.kernel, "do_" + self.name)(*args)


class Kernel:
    def __init__(self, fail=None):
        self.fail, self.last_error = fail, 0
        self.calls, self.closed, self.duplicates = [], [], []
        self.attribute_address = self.value_address = None
        self.created = self.terminated = False
        for name in dir(self):
            if name.startswith("do_"):
                setattr(self, name[3:], Function(self, name[3:]))

    def do_CreateJobObjectW(self, security, name):
        assert security is None and name is None
        return 101

    def do_SetInformationJobObject(self, job, info_class, value, size):
        assert job == 101 and info_class in (7, 9)
        if c.sizeof(c.c_void_p) == 8:
            assert size == (144 if info_class == 9 else 16)
        return 1

    def do_CreateIoCompletionPort(self, *args):
        return 102

    def do_GetCurrentProcess(self):
        return 99

    def do_DuplicateHandle(self, source, handle, target, out, access, inherit, options):
        assert source == target == 99 and inherit and options == 2
        value = 201 + len(self.duplicates)
        self.duplicates.append(value)
        c.cast(out, c.POINTER(c.c_void_p))[0] = value
        return 1

    def do_InitializeProcThreadAttributeList(self, buffer, count, flags, size):
        assert count == 1 and flags == 0
        c.cast(size, c.POINTER(c.c_size_t))[0] = 256
        if buffer is None:
            self.last_error = 122
            return 0
        if self.fail == "initialize":
            self.last_error = 87
            return 0
        self.attribute_address = c.addressof(buffer)
        return 1

    def do_UpdateProcThreadAttribute(self, attributes, flags, key, value, size, previous, returned):
        assert c.addressof(attributes) == self.attribute_address
        assert flags == 0 and key == 131085 and size == c.sizeof(c.c_void_p)
        assert previous is None and returned is None
        assert c.cast(value, c.POINTER(c.c_void_p))[0] == 101
        self.value_address = c.cast(value, c.c_void_p).value
        if self.fail == "update":
            self.last_error = 87
            return 0
        return 1

    def do_DeleteProcThreadAttributeList(self, attributes):
        assert c.addressof(attributes) == self.attribute_address
        # Attribute values and the owned job still exist through list cleanup.
        assert 101 not in self.closed
        if self.value_address is not None:
            assert c.c_void_p.from_address(self.value_address).value == 101

    def do_CreateProcessW(self, application, command, process_sa, thread_sa, inherit,
                          flags, environment, cwd, startup, process):
        assert process_sa is None and thread_sa is None and inherit
        assert flags & 0x80000 and flags & 4 and flags & 0x400
        startup_type = self.CreateProcessW.argtypes[-2]._type_

        class Extended(c.Structure):
            _fields_ = [("base", startup_type), ("attributes", c.c_void_p)]

        extended = c.cast(startup, c.POINTER(Extended)).contents
        assert extended.base.cb == c.sizeof(Extended)
        assert extended.attributes == self.attribute_address
        assert extended.base.stdin == 201 and extended.base.stdout == extended.base.stderr == 202
        if c.sizeof(c.c_void_p) == 8:
            assert c.sizeof(startup_type) == 104 and c.sizeof(Extended) == 112
            assert Extended.attributes.offset == 104
        gc.collect()
        assert c.c_void_p.from_address(self.value_address).value == 101
        if self.fail == "create":
            self.last_error = 5
            return 0
        target_type = self.CreateProcessW.argtypes[-1]._type_
        info = c.cast(process, c.POINTER(target_type)).contents
        info.process, info.thread, info.pid, info.tid = 301, 302, 401, 402
        self.created = True
        if self.fail == "interrupt_after_create":
            raise KeyboardInterrupt()
        return 1

    def do_IsProcessInJob(self, process, job, out):
        assert self.created and process == 301 and job == 101
        c.cast(out, c.POINTER(c.c_int))[0] = int(self.fail != "membership")
        return 1

    def do_ResumeThread(self, thread):
        assert thread == 302 and self.created
        assert "IsProcessInJob" in self.calls
        return 1

    def do_WaitForSingleObject(self, process, timeout):
        return 0 if self.terminated else 258

    def do_GetExitCodeProcess(self, process, out):
        c.cast(out, c.POINTER(c.c_uint32))[0] = 137
        return 1

    def do_TerminateJobObject(self, job, code):
        self.terminated = True
        return 1

    def do_TerminateProcess(self, process, code):
        self.terminated = True
        return 1

    def do_CloseHandle(self, handle):
        assert handle not in self.closed, "double close"
        self.closed.append(handle)
        if handle == 101 and self.created:
            self.terminated = True
        return 1

    def do_GetQueuedCompletionStatus(self, *args):
        return 0


class Controls(unittest.TestCase):
    def create(self, kernel):
        fake_msvcrt = types.ModuleType("msvcrt")
        fake_msvcrt.get_osfhandle = lambda fd: fd
        with patch.dict(sys.modules, {"msvcrt": fake_msvcrt}):
            with patch.object(c, "WinDLL", lambda *a, **k: kernel, create=True):
                with patch.object(c, "get_last_error", lambda: kernel.last_error, create=True):
                    with tempfile.TemporaryFile("w+b") as output:
                        child = queue.WindowsChild([sys.executable, "ignored.py"], Path.cwd(),
                                                   {"PATH": "CONTROL"}, output, 1024**3)
                        child.close()

    def test_ctypes_abi_and_atomic_creation_membership(self):
        kernel = Kernel()
        self.create(kernel)
        self.assertEqual(kernel.calls.count("CreateProcessW"), 1)
        self.assertNotIn("AssignProcessToJobObject", kernel.calls)
        self.assertLess(kernel.calls.index("UpdateProcThreadAttribute"), kernel.calls.index("CreateProcessW"))
        self.assertLess(kernel.calls.index("CreateProcessW"), kernel.calls.index("IsProcessInJob"))
        self.assertLess(kernel.calls.index("IsProcessInJob"), kernel.calls.index("ResumeThread"))
        self.assertEqual(kernel.calls.count("DeleteProcThreadAttributeList"), 1)
        self.assertEqual(set(kernel.closed), {101, 102, 201, 202, 301, 302})

    def test_unsupported_attribute_initialization_fails_closed(self):
        kernel = Kernel("initialize")
        with self.assertRaisesRegex(queue.Blocked, "INITIALIZE_JOB_ATTRIBUTES"):
            self.create(kernel)
        self.assertNotIn("CreateProcessW", kernel.calls)
        self.assertNotIn("DeleteProcThreadAttributeList", kernel.calls)
        self.assertEqual(set(kernel.closed), {101, 102, 201, 202})

    def test_update_failure_deletes_list_without_spawning(self):
        kernel = Kernel("update")
        with self.assertRaisesRegex(queue.Blocked, "SET_CREATION_JOB_LIST"):
            self.create(kernel)
        self.assertNotIn("CreateProcessW", kernel.calls)
        self.assertEqual(kernel.calls.count("DeleteProcThreadAttributeList"), 1)
        self.assertEqual(set(kernel.closed), {101, 102, 201, 202})

    def test_creation_failure_deletes_attribute_list(self):
        kernel = Kernel("create")
        with self.assertRaisesRegex(queue.Blocked, "CREATE_PROCESS"):
            self.create(kernel)
        self.assertNotIn("ResumeThread", kernel.calls)
        self.assertEqual(kernel.calls.count("DeleteProcThreadAttributeList"), 1)
        self.assertEqual(set(kernel.closed), {101, 102, 201, 202})

    def test_membership_failure_never_resumes_child(self):
        kernel = Kernel("membership")
        with self.assertRaisesRegex(queue.Blocked, "CREATED_PROCESS_NOT_IN_JOB"):
            self.create(kernel)
        self.assertNotIn("ResumeThread", kernel.calls)
        self.assertTrue(kernel.terminated)
        self.assertEqual(set(kernel.closed), {101, 102, 201, 202, 301, 302})

    def test_interrupt_after_native_creation_reclaims_written_handles(self):
        kernel = Kernel("interrupt_after_create")
        with self.assertRaises(KeyboardInterrupt):
            self.create(kernel)
        self.assertNotIn("ResumeThread", kernel.calls)
        self.assertTrue(kernel.terminated)
        self.assertEqual(kernel.calls.count("DeleteProcThreadAttributeList"), 1)
        self.assertEqual(set(kernel.closed), {101, 102, 201, 202, 301, 302})


if __name__ == "__main__":
    print("PURPOSE: offline Windows ctypes/cleanup contracts; NO native Windows acceptance", flush=True)
    unittest.main(verbosity=2)
