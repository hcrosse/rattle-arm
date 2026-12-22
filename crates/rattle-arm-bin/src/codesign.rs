//! Pure-Rust SHA-256 and Mach-O ad-hoc `LC_CODE_SIGNATURE` generator.
//!
//! Emits a `CSMAGIC_EMBEDDED_SIGNATURE` SuperBlob containing a version `0x20400`
//! `CSMAGIC_CODEDIRECTORY` with `CS_ADHOC | CS_LINKER_SIGNED` and 4 KiB SHA-256
//! page hashes so emitted ARM64 Mach-O binaries run natively on Apple Silicon
//! without invoking external `codesign`.

use crate::EmitError;

const CSMAGIC_CODEDIRECTORY: u32 = 0xfade_0c02;
const CSMAGIC_EMBEDDED_SIGNATURE: u32 = 0xfade_0cc0;
const CSSLOT_CODEDIRECTORY: u32 = 0;

const CS_CD_VERSION: u32 = 0x0002_0400;
const CS_ADHOC: u32 = 0x0000_0002;
const CS_LINKER_SIGNED: u32 = 0x0002_0000;
const CS_HASHTYPE_SHA256: u8 = 2;
const CS_HASH_SIZE_SHA256: u8 = 32;
const CS_PAGE_SHIFT: u8 = 12;
const CS_PAGE_SIZE: usize = 1 << CS_PAGE_SHIFT; // 4096 bytes
const CS_EXECSEG_MAIN_BINARY: u64 = 0x1;

const SUPERBLOB_HEADER_SIZE: u64 = 12; // magic, length, count
const BLOB_INDEX_SIZE: u64 = 8; // type, offset
const CODE_DIRECTORY_HEADER_SIZE: u64 = 88; // v0x20400 fixed header

fn checked_cd_layout(code_limit: u64, ident_len: usize) -> Result<(u32, u32, u32, u32), EmitError> {
    let n_code_slots_u64 = code_limit.div_ceil(CS_PAGE_SIZE as u64);
    let n_code_slots = u32::try_from(n_code_slots_u64).map_err(|_| EmitError::LayoutOverflow)?;
    let ident_bytes_len = u64::try_from(ident_len)
        .ok()
        .and_then(|n| n.checked_add(1))
        .ok_or(EmitError::LayoutOverflow)?;
    let hash_offset_u64 = CODE_DIRECTORY_HEADER_SIZE
        .checked_add(ident_bytes_len)
        .ok_or(EmitError::LayoutOverflow)?;
    let hash_offset = u32::try_from(hash_offset_u64).map_err(|_| EmitError::LayoutOverflow)?;
    let hashes_bytes = n_code_slots_u64
        .checked_mul(CS_HASH_SIZE_SHA256 as u64)
        .ok_or(EmitError::LayoutOverflow)?;
    let cd_len_u64 = hash_offset_u64
        .checked_add(hashes_bytes)
        .ok_or(EmitError::LayoutOverflow)?;
    let cd_len = u32::try_from(cd_len_u64).map_err(|_| EmitError::LayoutOverflow)?;
    let total_len_u64 = SUPERBLOB_HEADER_SIZE
        .checked_add(BLOB_INDEX_SIZE)
        .and_then(|v| v.checked_add(cd_len_u64))
        .ok_or(EmitError::LayoutOverflow)?;
    let total_len = u32::try_from(total_len_u64).map_err(|_| EmitError::LayoutOverflow)?;
    Ok((n_code_slots, hash_offset, cd_len, total_len))
}

/// Exact byte length of the ad-hoc `LC_CODE_SIGNATURE` SuperBlob for an image
/// whose signed prefix has length `code_limit` bytes and identifier `identifier`.
pub fn signature_size(code_limit: u64, identifier: &str) -> Result<u64, EmitError> {
    let (_, _, _, total_len) = checked_cd_layout(code_limit, identifier.len())?;
    Ok(total_len as u64)
}

/// Build an ad-hoc Mach-O embedded code signature covering `signed_bytes`
/// (`file[..code_signature_offset]`).
///
/// `exec_seg_base` and `exec_seg_limit` are the file offset and file size of `__TEXT`.
pub fn build_adhoc_signature(
    signed_bytes: &[u8],
    identifier: &str,
    exec_seg_base: u64,
    exec_seg_limit: u64,
) -> Result<Vec<u8>, EmitError> {
    let code_limit = signed_bytes.len() as u64;
    let ident_bytes = identifier.as_bytes();
    let ident_offset = CODE_DIRECTORY_HEADER_SIZE as u32;
    let (n_code_slots, hash_offset, cd_len, total_len) =
        checked_cd_layout(code_limit, ident_bytes.len())?;

    let mut out =
        Vec::with_capacity(usize::try_from(total_len).map_err(|_| EmitError::LayoutOverflow)?);

    // SuperBlob header (big-endian)
    out.extend_from_slice(&CSMAGIC_EMBEDDED_SIGNATURE.to_be_bytes());
    out.extend_from_slice(&total_len.to_be_bytes());
    out.extend_from_slice(&1u32.to_be_bytes()); // count = 1

    // BlobIndex[0] -> CodeDirectory
    out.extend_from_slice(&CSSLOT_CODEDIRECTORY.to_be_bytes());
    out.extend_from_slice(&((SUPERBLOB_HEADER_SIZE + BLOB_INDEX_SIZE) as u32).to_be_bytes());

    // CodeDirectory v0x20400 header (88 bytes, big-endian)
    let (code_limit32, code_limit64) = match u32::try_from(code_limit) {
        Ok(v) => (v, 0u64),
        Err(_) => (0u32, code_limit),
    };

    out.extend_from_slice(&CSMAGIC_CODEDIRECTORY.to_be_bytes());
    out.extend_from_slice(&cd_len.to_be_bytes());
    out.extend_from_slice(&CS_CD_VERSION.to_be_bytes());
    out.extend_from_slice(&(CS_ADHOC | CS_LINKER_SIGNED).to_be_bytes());
    out.extend_from_slice(&hash_offset.to_be_bytes());
    out.extend_from_slice(&ident_offset.to_be_bytes());
    out.extend_from_slice(&0u32.to_be_bytes()); // nSpecialSlots
    out.extend_from_slice(&n_code_slots.to_be_bytes());
    out.extend_from_slice(&code_limit32.to_be_bytes());
    out.push(CS_HASH_SIZE_SHA256);
    out.push(CS_HASHTYPE_SHA256);
    out.push(0); // platform
    out.push(CS_PAGE_SHIFT);
    out.extend_from_slice(&0u32.to_be_bytes()); // spare2
    out.extend_from_slice(&0u32.to_be_bytes()); // scatterOffset
    out.extend_from_slice(&0u32.to_be_bytes()); // teamOffset
    out.extend_from_slice(&0u32.to_be_bytes()); // spare3
    out.extend_from_slice(&code_limit64.to_be_bytes());
    out.extend_from_slice(&exec_seg_base.to_be_bytes());
    out.extend_from_slice(&exec_seg_limit.to_be_bytes());
    out.extend_from_slice(&CS_EXECSEG_MAIN_BINARY.to_be_bytes());

    // Identifier (NUL-terminated)
    out.extend_from_slice(ident_bytes);
    out.push(0);

    // Code slot hashes (4 KiB pages)
    for chunk in signed_bytes.chunks(CS_PAGE_SIZE) {
        let digest = sha256(chunk);
        out.extend_from_slice(&digest);
    }

    debug_assert_eq!(out.len(), total_len as usize);
    Ok(out)
}

/// Pure-Rust FIPS 180-4 SHA-256.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];

    let mut state: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];

    let compress = |state: &mut [u32; 8], block: &[u8; 64]| {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[4 * i],
                block[4 * i + 1],
                block[4 * i + 2],
                block[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    };

    let (blocks, rem) = data.as_chunks::<64>();
    for block in blocks {
        compress(&mut state, block);
    }

    let mut pad = [0u8; 128];
    pad[..rem.len()].copy_from_slice(rem);
    pad[rem.len()] = 0x80;

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let final_len = if rem.len() < 56 { 64 } else { 128 };
    pad[final_len - 8..final_len].copy_from_slice(&bit_len.to_be_bytes());

    let first: &[u8; 64] = pad[..64].try_into().expect("64-byte block");
    compress(&mut state, first);
    if final_len == 128 {
        let second: &[u8; 64] = pad[64..128].try_into().expect("64-byte block");
        compress(&mut state, second);
    }

    let mut digest = [0u8; 32];
    for (i, word) in state.iter().enumerate() {
        digest[4 * i..4 * i + 4].copy_from_slice(&word.to_be_bytes());
    }
    digest
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn sha256_nist_vectors() {
        assert_eq!(
            hex(&sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            hex(&sha256(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn signature_size_matches_output_len() {
        let data = vec![0xabu8; 5000];
        let sig = build_adhoc_signature(&data, "test-bin", 0, 0x4000).unwrap();
        assert_eq!(
            sig.len() as u64,
            signature_size(data.len() as u64, "test-bin").unwrap()
        );
    }
}
