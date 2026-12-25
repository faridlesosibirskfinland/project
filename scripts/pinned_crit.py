"""Rebuild the registered zip with its original prefix. Keep all data blocks."""
import hashlib, io, struct, zipfile
REV = "9150b1222b1d4ba82ef514aa68ed403f5db247ba"
URL = "https://codeload.github.com/irecsys/MCRecKit/zip/" + REV
SHA = "f561e0ef53c991cc1d5b4f4be296d872db155e2373e18f46cba4af9dce0aae18"
SIZE = 8448783

def require(test, code):
    if not test:
        raise ValueError(code)

def normalize(src):
    prefix = ("MCRecKit-" + REV + "/").encode("ascii")
    target = b"MCRecKit-main/"
    with zipfile.ZipFile(io.BytesIO(src)) as z:
        require(z.comment==REV.encode() and len(z.infolist())==264,"BAD_REVISION")
        items=z.infolist()
        start=z.start_dir
    tail=len(src)-22-len(REV)
    require(src[tail:tail+4]==b'PK\x05\x06' and 0<start<tail,"BAD_ZIP")
    out=bytearray()
    offsets={}
    def append(block, pos, lenpos):
        h=bytearray(block[:pos])
        size=struct.unpack_from("<H",h,lenpos)[0]
        require(block[pos:pos+len(prefix)]==prefix and size>=len(prefix),"BAD_PREFIX")
        struct.pack_into("<H",h,lenpos,size-len(prefix)+len(target))
        out.extend(h)
        out.extend(target)
        out.extend(block[pos+len(prefix):])
    bounds=sorted(i.header_offset for i in items)+[start]
    for i,offset in enumerate(bounds[:-1]):
        require(src[offset:offset+4]==b'PK\x03\x04',"BAD_LOCAL_HEADER")
        offsets[offset]=len(out)
        append(src[offset:bounds[i+1]],30,26)
    cd=len(out)
    cursor=start
    for _ in items:
        require(src[cursor:cursor+4]==b'PK\x01\x02',"BAD_CENTRAL_HEADER")
        end=cursor+46+sum(struct.unpack_from('<HHH',src,cursor+28))
        block=bytearray(src[cursor:end])
        old=struct.unpack_from('<I',block,42)[0]
        struct.pack_into('<I',block,42,offsets[old])
        append(block,46,28)
        cursor=end
    require(cursor==tail,'BAD_OFFSET')
    eocd=bytearray(src[tail:])
    struct.pack_into('<II',eocd,12,len(out)-cd,cd)
    out.extend(eocd)
    require(len(out)==SIZE and hashlib.sha256(out).hexdigest()==SHA,'REGISTRY_MISMATCH')
    return bytes(out)

