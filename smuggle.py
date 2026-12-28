"""Decoder of Meshsmuggler PNG chunks (https://github.com/UnlimitedEditing/Meshsmuggler, MIT)."""

import gzip
import struct
import zlib

MAGIC = b"M3DS"
VERSION = 1
FLAG_GZIP = 0x01
HEADER_FMT = ">4sBBHHQIIQIH"
HEADER_SIZE = struct.calcsize(HEADER_FMT)


def _parse_chunk(flat: bytes, source_name: str) -> dict:
    if len(flat) < HEADER_SIZE:
        raise ValueError(f"{source_name}: too small to be a smuggled image")
    (magic, version, flags, chunk_index, chunk_count,
     blob_total, chunk_payload_len, chunk_crc,
     orig_len, orig_crc, fname_len) = struct.unpack(HEADER_FMT, flat[:HEADER_SIZE])
    if magic != MAGIC:
        raise ValueError(f"{source_name}: not a smuggled image (bad magic)")
    if version != VERSION:
        raise ValueError(f"{source_name}: unsupported container version {version}")
    pos = HEADER_SIZE
    filename = flat[pos:pos + fname_len].decode("utf-8", "replace")
    pos += fname_len
    payload = flat[pos:pos + chunk_payload_len]
    if len(payload) != chunk_payload_len:
        raise ValueError(
            f"{source_name}: payload truncated (have {len(payload)}, "
            f"need {chunk_payload_len}) -- the image was likely resized/re-encoded")
    if (zlib.crc32(payload) & 0xFFFFFFFF) != chunk_crc:
        raise ValueError(
            f"{source_name}: chunk CRC mismatch -- pixels were altered "
            f"(lossy re-encode or resize somewhere in the pipeline)")
    return {
        "flags": flags, "chunk_index": chunk_index, "chunk_count": chunk_count,
        "blob_total": blob_total, "orig_len": orig_len, "orig_crc": orig_crc,
        "filename": filename, "payload": payload,
    }


def reconstruct_from_arrays(arrays):
    """Reconstruct (data_bytes, filename) from a list of HxWx3 uint8 RGB arrays."""
    parsed = [_parse_chunk(arr.reshape(-1).tobytes(), f"image[{i}]") for i, arr in enumerate(arrays)]
    parsed.sort(key=lambda d: d["chunk_index"])

    head = parsed[0]
    chunk_count = head["chunk_count"]
    flags, filename = head["flags"], head["filename"]
    orig_len, orig_crc, blob_total = head["orig_len"], head["orig_crc"], head["blob_total"]

    if len(parsed) != chunk_count:
        raise ValueError(
            f"this 3D model is stored in {chunk_count} PNGs but {len(parsed)} arrived; "
            f"give all of them (/image1: /image2: ...), any order")
    indices = [d["chunk_index"] for d in parsed]
    if indices != list(range(chunk_count)):
        raise ValueError(f"chunk indices are wrong or duplicated: {indices}")

    blob = b"".join(d["payload"] for d in parsed)
    if len(blob) != blob_total:
        raise ValueError(f"reassembled blob is {len(blob)} bytes, expected {blob_total}")

    data = gzip.decompress(blob) if (flags & FLAG_GZIP) else blob
    if len(data) != orig_len:
        raise ValueError(f"decoded size {len(data)} != expected {orig_len}")
    if (zlib.crc32(data) & 0xFFFFFFFF) != orig_crc:
        raise ValueError("final CRC mismatch -- data corrupted in transit")

    return data, (filename or "recovered.bin")
