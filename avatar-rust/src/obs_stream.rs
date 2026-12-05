use anyhow::{Context, Result};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

pub const OBS_SHM_PATH: &str = "/dev/shm/iroha_v5_obs.bin";
pub const OBS_MAGIC: &[u8; 8] = b"IROHAOBS";
pub const OBS_VERSION: u32 = 1;
pub const OBS_IMG_SIZE: u32 = 128;
pub const OBS_TACTILE_DIM: usize = 16;
pub const OBS_BONE_QUATS_DIM: usize = 88;
pub const OBS_RGB_BYTES: usize = (OBS_IMG_SIZE as usize) * (OBS_IMG_SIZE as usize) * 3;
pub const OBS_PACKET_BYTES: usize =
    48 + OBS_TACTILE_DIM * 4 + OBS_BONE_QUATS_DIM * 4 + OBS_RGB_BYTES * 2;

pub fn write_obs_packet(
    path: &Path,
    seq: u64,
    keytar_mode: u32,
    tactile: &[f32; OBS_TACTILE_DIM],
    bone_quats: &[f32; OBS_BONE_QUATS_DIM],
    front_rgb: &[u8],
    side_rgb: &[u8],
) -> Result<()> {
    anyhow::ensure!(
        front_rgb.len() == OBS_RGB_BYTES && side_rgb.len() == OBS_RGB_BYTES,
        "obs RGB size mismatch: front={} side={} expected={}",
        front_rgb.len(),
        side_rgb.len(),
        OBS_RGB_BYTES
    );

    let ts_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);

    let mut buf = Vec::with_capacity(OBS_PACKET_BYTES);
    buf.extend_from_slice(OBS_MAGIC);
    buf.extend_from_slice(&OBS_VERSION.to_le_bytes());
    buf.extend_from_slice(&seq.to_le_bytes());
    buf.extend_from_slice(&ts_ms.to_le_bytes());
    buf.extend_from_slice(&OBS_IMG_SIZE.to_le_bytes());
    buf.extend_from_slice(&OBS_IMG_SIZE.to_le_bytes());
    buf.extend_from_slice(&(OBS_TACTILE_DIM as u32).to_le_bytes());
    buf.extend_from_slice(&(OBS_BONE_QUATS_DIM as u32).to_le_bytes());
    buf.extend_from_slice(&keytar_mode.to_le_bytes());

    for &v in tactile {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    for &v in bone_quats {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf.extend_from_slice(front_rgb);
    buf.extend_from_slice(side_rgb);

    debug_assert_eq!(buf.len(), OBS_PACKET_BYTES);

    let tmp_path = path.with_extension("bin.tmp");
    std::fs::write(&tmp_path, &buf)
        .with_context(|| format!("write obs tmp {}", tmp_path.display()))?;
    std::fs::rename(&tmp_path, path)
        .with_context(|| format!("rename obs {} -> {}", tmp_path.display(), path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn obs_packet_roundtrip_layout() {
        let tmp = std::env::temp_dir().join("iroha_v5_obs_unit_test.bin");
        let mut tactile = [0.0_f32; OBS_TACTILE_DIM];
        tactile[0] = 0.75;
        tactile[8] = 0.042;
        let mut bone_quats = [0.0_f32; OBS_BONE_QUATS_DIM];
        bone_quats[3] = 1.0;
        let front = vec![123u8; OBS_RGB_BYTES];
        let side = vec![77u8; OBS_RGB_BYTES];

        write_obs_packet(&tmp, 42, 1, &tactile, &bone_quats, &front, &side).expect("write obs");
        let raw = std::fs::read(&tmp).expect("read obs");
        let _ = std::fs::remove_file(&tmp);

        assert_eq!(raw.len(), OBS_PACKET_BYTES);
        assert_eq!(OBS_PACKET_BYTES, 98_768);
        assert_eq!(&raw[0..8], OBS_MAGIC);
        assert_eq!(u32::from_le_bytes(raw[8..12].try_into().unwrap()), 1);
        assert_eq!(u64::from_le_bytes(raw[12..20].try_into().unwrap()), 42);
        assert_eq!(u32::from_le_bytes(raw[28..32].try_into().unwrap()), 128);
        assert_eq!(u32::from_le_bytes(raw[32..36].try_into().unwrap()), 128);
        assert_eq!(u32::from_le_bytes(raw[36..40].try_into().unwrap()), 16);
        assert_eq!(u32::from_le_bytes(raw[40..44].try_into().unwrap()), 88);
        assert_eq!(u32::from_le_bytes(raw[44..48].try_into().unwrap()), 1);
        assert!((f32::from_le_bytes(raw[48..52].try_into().unwrap()) - 0.75).abs() < 1e-6);
        assert_eq!(raw[48 + 16 * 4 + 88 * 4], 123);
        assert_eq!(raw[48 + 16 * 4 + 88 * 4 + OBS_RGB_BYTES], 77);
    }
}
