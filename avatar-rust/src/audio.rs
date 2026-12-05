use anyhow::{bail, Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use std::io::Write;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

pub fn load_wav_mono_f32(path: &Path) -> Result<(Vec<f32>, u32)> {
    let bytes = std::fs::read(path).with_context(|| format!("Failed to read WAV {:?}", path))?;
    parse_wav_bytes(&bytes)
}

pub fn parse_wav_bytes(bytes: &[u8]) -> Result<(Vec<f32>, u32)> {
    if bytes.len() < 44 {
        bail!("WAV too short");
    }
    if &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        bail!("Invalid RIFF/WAVE header");
    }
    let mut offset = 12usize;
    let mut audio_fmt = 1u16;
    let mut channels = 1u16;
    let mut sample_rate = 22050u32;
    let mut bits_per_sample = 16u16;
    let mut data_slice: &[u8] = &[];

    while offset + 8 <= bytes.len() {
        let cid = &bytes[offset..offset + 4];
        let csize = u32::from_le_bytes([bytes[offset + 4], bytes[offset + 5], bytes[offset + 6], bytes[offset + 7]]) as usize;
        let cstart = offset + 8;
        if cid == b"fmt " && cstart + 16 <= bytes.len() {
            audio_fmt = u16::from_le_bytes([bytes[cstart], bytes[cstart + 1]]);
            channels = u16::from_le_bytes([bytes[cstart + 2], bytes[cstart + 3]]).max(1);
            sample_rate = u32::from_le_bytes([bytes[cstart + 4], bytes[cstart + 5], bytes[cstart + 6], bytes[cstart + 7]]).max(8000);
            bits_per_sample = u16::from_le_bytes([bytes[cstart + 14], bytes[cstart + 15]]);
        } else if cid == b"data" {
            let end = (cstart + csize).min(bytes.len());
            data_slice = &bytes[cstart..end];
            break;
        }
        offset = cstart + csize + (csize & 1);
    }

    if data_slice.is_empty() {
        bail!("Empty WAV data chunk");
    }

    let ch = channels as usize;
    let mono = match (audio_fmt, bits_per_sample) {
        (1, 8) => {
            let n = data_slice.len() / ch;
            let mut out = Vec::with_capacity(n);
            for f in 0..n {
                let mut sum = 0.0_f32;
                for c in 0..ch {
                    sum += (data_slice[f * ch + c] as f32 - 128.0) / 128.0;
                }
                out.push(sum / ch as f32);
            }
            out
        }
        (1, 16) => {
            let n = data_slice.len() / (2 * ch);
            let mut out = Vec::with_capacity(n);
            for f in 0..n {
                let mut sum = 0.0_f32;
                for c in 0..ch {
                    let i = (f * ch + c) * 2;
                    let s = i16::from_le_bytes([data_slice[i], data_slice[i + 1]]);
                    sum += s as f32 / 32768.0;
                }
                out.push(sum / ch as f32);
            }
            out
        }
        (3, 32) => {
            let n = data_slice.len() / (4 * ch);
            let mut out = Vec::with_capacity(n);
            for f in 0..n {
                let mut sum = 0.0_f32;
                for c in 0..ch {
                    let i = (f * ch + c) * 4;
                    let s = f32::from_le_bytes([data_slice[i], data_slice[i + 1], data_slice[i + 2], data_slice[i + 3]]);
                    sum += s;
                }
                out.push((sum / ch as f32).clamp(-1.0, 1.0));
            }
            out
        }
        _ => bail!("Unsupported WAV format={} bits={}", audio_fmt, bits_per_sample),
    };
    Ok((mono, sample_rate))
}

/// Prepends 180 ms of digital silence (for clean PipeWire/Bluetooth A2DP stream wakeup),
/// applies 12 ms cosine fade-in/out on the speech body, and appends 120 ms silence tail.
pub fn prepare_playback_pcm(mono: &[f32], sample_rate: u32) -> (Vec<f32>, usize) {
    let sr = sample_rate.max(8000) as f32;
    let preroll = (sr * 0.18).round() as usize;
    let tail = (sr * 0.12).round() as usize;
    let fade = ((sr * 0.012).round() as usize).min(mono.len() / 2);

    let mut out = Vec::with_capacity(preroll + mono.len() + tail);
    out.resize(preroll, 0.0);
    out.extend_from_slice(mono);
    if fade > 0 {
        for i in 0..fade {
            let t = (i as f32 + 0.5) / fade as f32;
            let gain = 0.5 * (1.0 - (std::f32::consts::PI * t).cos());
            out[preroll + i] *= gain;
            let end_idx = preroll + mono.len() - 1 - i;
            out[end_idx] *= gain;
        }
    }
    out.resize(out.len() + tail, 0.0);
    (out, preroll)
}

fn goertzel_mag(samples: &[f32], sample_rate: f32, target_hz: f32) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let n = samples.len() as f32;
    let omega = std::f32::consts::TAU * target_hz / sample_rate;
    let coeff = 2.0 * omega.cos();
    let mut s0;
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    for (i, &x) in samples.iter().enumerate() {
        let hann = 0.5 * (1.0 - (std::f32::consts::TAU * (i as f32) / n).cos());
        s0 = x * hann + coeff * s1 - s2;
        s2 = s1;
        s1 = s0;
    }
    let power = (s1 * s1 + s2 * s2 - coeff * s1 * s2).max(0.0);
    power.sqrt() / (n * 0.5)
}

/// Computes [aa, ih, ou, ee, oh] lip-sync weights from a mono PCM slice.
pub fn analyze_vowel_bands(samples: &[f32], sample_rate: u32) -> [f32; 5] {
    if samples.is_empty() {
        return [0.0; 5];
    }
    let sr = sample_rate as f32;
    let band_avg = |freqs: &[f32]| -> f32 {
        let sum: f32 = freqs.iter().map(|&f| goertzel_mag(samples, sr, f)).sum();
        sum / (freqs.len() as f32)
    };
    let low = band_avg(&[260.0, 380.0, 480.0]); // ou: 200-550 Hz
    let low_mid = band_avg(&[620.0, 750.0, 880.0]); // oh: 550-950 Hz
    let mid = band_avg(&[1050.0, 1250.0, 1450.0]); // aa: 950-1600 Hz
    let high_mid = band_avg(&[1750.0, 2100.0, 2400.0]); // ee: 1600-2600 Hz
    let high = band_avg(&[2800.0, 3300.0, 3800.0]); // ih: 2600-4000 Hz

    [
        (mid * 3.8).clamp(0.0, 1.0),      // aa
        (high * 4.5).clamp(0.0, 1.0),     // ih
        (low * 2.8).clamp(0.0, 1.0),      // ou
        (high_mid * 4.0).clamp(0.0, 1.0), // ee
        (low_mid * 3.2).clamp(0.0, 1.0),  // oh
    ]
}

struct NativePlayer {
    child: Child,
    started_at: Instant,
    preroll_sec: f64,
    total_dur_sec: f64,
    samples: Vec<f32>,
    sample_rate: u32,
}

impl Drop for NativePlayer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

struct ActiveStream {
    _stream: cpal::Stream,
    samples: Arc<Vec<f32>>,
    sample_rate: u32,
    cursor: Arc<AtomicUsize>,
    finished: Arc<AtomicBool>,
}

enum PlaybackBackend {
    Native(NativePlayer),
    Cpal(ActiveStream),
}

pub struct AudioLipSync {
    active: Option<PlaybackBackend>,
    synthetic_timer: f32,
    vowels: [f32; 5], // aa, ih, ou, ee, oh
}

impl Default for AudioLipSync {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioLipSync {
    pub fn new() -> Self {
        Self {
            active: None,
            synthetic_timer: 0.0,
            vowels: [0.0; 5],
        }
    }

    pub fn stop(&mut self) {
        self.active = None;
        self.synthetic_timer = 0.0;
    }

    pub fn speak(&mut self, audio_path: &str, duration_hint: f32) {
        self.stop();
        if !audio_path.is_empty() {
            let p = Path::new(audio_path);
            if p.exists() {
                if let Ok((mono, sr)) = load_wav_mono_f32(p) {
                    if !mono.is_empty() {
                        if self.start_native_player(&mono, sr).is_ok() {
                            return;
                        }
                        if self.start_cpal_stream(&mono, sr).is_ok() {
                            return;
                        }
                    }
                }
            }
        }
        self.synthetic_timer = duration_hint.max(1.0);
    }

    fn start_native_player(&mut self, mono: &[f32], sr: u32) -> Result<()> {
        let (padded, preroll) = prepare_playback_pcm(mono, sr);
        let rate_str = sr.to_string();

        let spawned = Command::new("pw-play")
            .args([
                "--raw",
                "--format",
                "f32",
                "--rate",
                &rate_str,
                "--channels",
                "1",
                "--latency",
                "100ms",
                "-",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .or_else(|_| {
                Command::new("paplay")
                    .args([
                        "--raw",
                        "--format=float32le",
                        &format!("--rate={rate_str}"),
                        "--channels=1",
                        "--client-name=iroha-avatar",
                        "--stream-name=voice",
                    ])
                    .stdin(Stdio::piped())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .spawn()
            });

        let mut child = spawned.context("Neither pw-play nor paplay available")?;
        let mut stdin = child.stdin.take().context("Failed to open player stdin")?;
        let total_dur_sec = padded.len() as f64 / sr as f64;
        let preroll_sec = preroll as f64 / sr as f64;

        std::thread::Builder::new()
            .name("iroha-audio-pipe".into())
            .spawn(move || {
                let bytes: &[u8] = bytemuck::cast_slice(&padded);
                let _ = stdin.write_all(bytes);
                let _ = stdin.flush();
            })
            .ok();

        self.active = Some(PlaybackBackend::Native(NativePlayer {
            child,
            started_at: Instant::now(),
            preroll_sec,
            total_dur_sec,
            samples: mono.to_vec(),
            sample_rate: sr,
        }));
        Ok(())
    }

    fn start_cpal_stream(&mut self, mono: &[f32], src_sr: u32) -> Result<()> {
        let host = cpal::default_host();
        let device = host.default_output_device().context("No audio output device")?;
        let config = device.default_output_config()?;
        let out_sr = config.sample_rate().0;
        let out_ch = config.channels() as usize;
        let sample_fmt = config.sample_format();

        let (padded, _) = prepare_playback_pcm(mono, src_sr);
        let resampled = if out_sr != src_sr {
            let ratio = src_sr as f64 / out_sr as f64;
            let out_len = ((padded.len() as f64) / ratio).ceil() as usize;
            let mut out = Vec::with_capacity(out_len);
            for i in 0..out_len {
                let pos = (i as f64) * ratio;
                let idx = (pos.floor() as usize).min(padded.len() - 1);
                let idx1 = (idx + 1).min(padded.len() - 1);
                let frac = (pos - (idx as f64)) as f32;
                out.push(padded[idx] * (1.0 - frac) + padded[idx1] * frac);
            }
            out
        } else {
            padded
        };

        let samples = Arc::new(resampled);
        let samples_cb = Arc::clone(&samples);
        let cursor = Arc::new(AtomicUsize::new(0));
        let cursor_cb = Arc::clone(&cursor);
        let finished = Arc::new(AtomicBool::new(false));
        let finished_cb = Arc::clone(&finished);

        let mut stream_cfg: cpal::StreamConfig = config.into();
        stream_cfg.buffer_size = cpal::BufferSize::Fixed(2048);

        let err_fn = |err| {
            eprintln!("[iroha-avatar] audio stream error: {err}");
        };

        let stream = match sample_fmt {
            cpal::SampleFormat::F32 => {
                let s_cb = Arc::clone(&samples_cb);
                let c_cb = Arc::clone(&cursor_cb);
                let f_cb = Arc::clone(&finished_cb);
                device.build_output_stream(
                    &stream_cfg,
                    move |data: &mut [f32], _| {
                        let mut pos = c_cb.load(Ordering::Relaxed);
                        for frame in data.chunks_mut(out_ch) {
                            let s = if pos < s_cb.len() {
                                let v = s_cb[pos];
                                pos += 1;
                                v
                            } else {
                                f_cb.store(true, Ordering::Relaxed);
                                0.0
                            };
                            for ch in frame.iter_mut() {
                                *ch = s;
                            }
                        }
                        c_cb.store(pos, Ordering::Relaxed);
                    },
                    err_fn,
                    None,
                )?
            }
            cpal::SampleFormat::I16 => {
                let s_cb = Arc::clone(&samples_cb);
                let c_cb = Arc::clone(&cursor_cb);
                let f_cb = Arc::clone(&finished_cb);
                device.build_output_stream(
                    &stream_cfg,
                    move |data: &mut [i16], _| {
                        let mut pos = c_cb.load(Ordering::Relaxed);
                        for frame in data.chunks_mut(out_ch) {
                            let s = if pos < s_cb.len() {
                                let v = s_cb[pos];
                                pos += 1;
                                (v.clamp(-1.0, 1.0) * 32767.0) as i16
                            } else {
                                f_cb.store(true, Ordering::Relaxed);
                                0
                            };
                            for ch in frame.iter_mut() {
                                *ch = s;
                            }
                        }
                        c_cb.store(pos, Ordering::Relaxed);
                    },
                    err_fn,
                    None,
                )?
            }
            cpal::SampleFormat::U16 => {
                let s_cb = Arc::clone(&samples_cb);
                let c_cb = Arc::clone(&cursor_cb);
                let f_cb = Arc::clone(&finished_cb);
                device.build_output_stream(
                    &stream_cfg,
                    move |data: &mut [u16], _| {
                        let mut pos = c_cb.load(Ordering::Relaxed);
                        for frame in data.chunks_mut(out_ch) {
                            let s = if pos < s_cb.len() {
                                let v = s_cb[pos];
                                pos += 1;
                                ((v.clamp(-1.0, 1.0) * 0.5 + 0.5) * 65535.0) as u16
                            } else {
                                f_cb.store(true, Ordering::Relaxed);
                                32768
                            };
                            for ch in frame.iter_mut() {
                                *ch = s;
                            }
                        }
                        c_cb.store(pos, Ordering::Relaxed);
                    },
                    err_fn,
                    None,
                )?
            }
            other => bail!("Unsupported cpal sample format: {other:?}"),
        };
        stream.play()?;

        self.active = Some(PlaybackBackend::Cpal(ActiveStream {
            _stream: stream,
            samples,
            sample_rate: out_sr,
            cursor,
            finished,
        }));
        Ok(())
    }

    /// Updates lip-sync vowel targets and returns `(speaking_active, [aa, ih, ou, ee, oh])`.
    pub fn update(&mut self, dt: f32, breath_time: f32, is_speaking_state: bool) -> (bool, [f32; 5]) {
        if !is_speaking_state {
            let k = (dt * 12.0).min(1.0);
            for v in &mut self.vowels {
                *v += (0.0 - *v) * k;
            }
            return (false, self.vowels);
        }

        let mut speaking_active = false;
        let mut clear_active = false;

        match self.active.as_mut() {
            Some(PlaybackBackend::Native(np)) => {
                let exited = matches!(np.child.try_wait(), Ok(Some(_)));
                let elapsed = np.started_at.elapsed().as_secs_f64();
                if !exited && elapsed < np.total_dur_sec + 0.35 {
                    speaking_active = true;
                    let speech_t = (elapsed - np.preroll_sec).max(0.0);
                    let pos = (speech_t * np.sample_rate as f64) as usize;
                    let win = 512usize.min(np.samples.len());
                    if win > 0 {
                        let start = pos
                            .saturating_sub(win / 2)
                            .min(np.samples.len().saturating_sub(win));
                        let target = analyze_vowel_bands(&np.samples[start..start + win], np.sample_rate);
                        let k = (dt * 18.0).min(1.0);
                        for i in 0..5 {
                            self.vowels[i] += (target[i] - self.vowels[i]) * k;
                        }
                    }
                } else {
                    clear_active = true;
                }
            }
            Some(PlaybackBackend::Cpal(act)) => {
                if !act.finished.load(Ordering::Relaxed) {
                    speaking_active = true;
                    let pos = act.cursor.load(Ordering::Relaxed);
                    let win = 512usize.min(act.samples.len());
                    if win > 0 {
                        let start = pos
                            .saturating_sub(win / 2)
                            .min(act.samples.len().saturating_sub(win));
                        let target = analyze_vowel_bands(&act.samples[start..start + win], act.sample_rate);
                        let k = (dt * 18.0).min(1.0);
                        for i in 0..5 {
                            self.vowels[i] += (target[i] - self.vowels[i]) * k;
                        }
                    }
                } else {
                    clear_active = true;
                }
            }
            None => {
                if self.synthetic_timer > 0.0 {
                    speaking_active = true;
                    self.synthetic_timer = (self.synthetic_timer - dt).max(0.0);
                    let wave = (breath_time * 14.0).sin().abs();
                    self.vowels = [
                        wave * 0.70,
                        wave * 0.20,
                        (1.0 - wave) * 0.35,
                        (1.0 - wave) * 0.25,
                        wave * 0.30,
                    ];
                } else {
                    let k = (dt * 12.0).min(1.0);
                    for v in &mut self.vowels {
                        *v += (0.0 - *v) * k;
                    }
                }
            }
        }

        if clear_active {
            self.active = None;
        }

        (speaking_active, self.vowels)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_test_wav(freq_hz: f32, sample_rate: u32, n_samples: usize) -> Vec<u8> {
        let mut pcm = Vec::with_capacity(n_samples * 2);
        for i in 0..n_samples {
            let t = i as f32 / sample_rate as f32;
            let s = (std::f32::consts::TAU * freq_hz * t).sin() * 0.8;
            pcm.extend_from_slice(&((s * 32767.0) as i16).to_le_bytes());
        }
        let data_len = pcm.len() as u32;
        let riff_len = 36 + data_len;
        let mut wav = Vec::with_capacity(44 + pcm.len());
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&riff_len.to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&1u16.to_le_bytes()); // mono
        wav.extend_from_slice(&sample_rate.to_le_bytes());
        wav.extend_from_slice(&(sample_rate * 2).to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_len.to_le_bytes());
        wav.extend_from_slice(&pcm);
        wav
    }

    #[test]
    fn wav_parser_and_vowel_bands_peak_on_aa() {
        let wav = make_test_wav(1250.0, 22050, 1024);
        let (mono, sr) = parse_wav_bytes(&wav).expect("parse wav");
        assert_eq!(sr, 22050);
        assert_eq!(mono.len(), 1024);

        let vowels = analyze_vowel_bands(&mono[..512], sr);
        assert!(vowels[0] > 0.5, "expected aa > 0.5, got {:?}", vowels);
        assert!(vowels[0] > vowels[2] * 2.0);
        assert!(vowels[0] > vowels[1] * 2.0);

        let silence = vec![0.0_f32; 512];
        let quiet = analyze_vowel_bands(&silence, sr);
        assert!(quiet.iter().all(|&v| v < 1e-4));
    }

    #[test]
    fn prepare_playback_pcm_adds_preroll_and_smooth_fade() {
        let sr = 22050u32;
        let mono = vec![1.0_f32; 4000];
        let (padded, preroll) = prepare_playback_pcm(&mono, sr);
        let expected_preroll = (22050.0 * 0.18_f32).round() as usize;
        assert_eq!(preroll, expected_preroll);
        assert!(padded[..preroll].iter().all(|&x| x == 0.0));
        // Fade-in starts near 0 and rises monotonically
        assert!(padded[preroll] < 0.05);
        assert!(padded[preroll + 50] > padded[preroll]);
        assert!((padded[preroll + 1000] - 1.0).abs() < 1e-5);
        // Fade-out ends near 0 and tail is silent
        let speech_end = preroll + mono.len();
        assert!(padded[speech_end - 1] < 0.05);
        assert!(padded[speech_end..].iter().all(|&x| x == 0.0));
    }
}
