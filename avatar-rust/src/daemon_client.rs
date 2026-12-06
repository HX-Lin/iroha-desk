use serde_json::Value;
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::Duration;
use tungstenite::Message;

use crate::motion::MotionClip;
use crate::physics::PhysicsParams;
use crate::vrm::KeytarMode;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AvatarStateCmd {
    Full,
    Docked,
    Sleep,
}

#[derive(Clone, Debug)]
pub enum DaemonEvent {
    WsConnected(bool),
    WorkspaceBusy(bool),
    SetState(AvatarStateCmd),
    Speak {
        display_text: String,
        emotion: String,
        audio_path: String,
        duration_hint: f32,
    },
    Listening(bool),
    KeytarMode(KeytarMode),
    StudioCamera {
        yaw: f32,
        pitch: f32,
        dist: f32,
    },
    StudioPhysics(PhysicsParams),
    StudioImpulse {
        kind: String,
        magnitude: f32,
    },
    Motion(MotionClip),
    ChatReplyDone {
        ok: bool,
        #[allow(dead_code)]
        error: Option<String>,
    },
    VoiceActionDone {
        active: bool,
        ok: bool,
        #[allow(dead_code)]
        error: Option<String>,
    },
}

pub fn parse_ws_message(raw: &str) -> Option<DaemonEvent> {
    let v: Value = serde_json::from_str(raw).ok()?;
    let msg_type = v.get("type")?.as_str()?;
    match msg_type {
        "workspace_busy" => {
            let busy = v.get("busy").and_then(|b| b.as_bool()).unwrap_or(false);
            Some(DaemonEvent::WorkspaceBusy(busy))
        }
        "set_state" => {
            let s = v.get("state").and_then(|x| x.as_str()).unwrap_or("FULL");
            let cmd = match s.trim().to_uppercase().as_str() {
                "DOCKED" => AvatarStateCmd::Docked,
                "SLEEP" => AvatarStateCmd::Sleep,
                _ => AvatarStateCmd::Full,
            };
            Some(DaemonEvent::SetState(cmd))
        }
        "speak" => {
            let emotion = v.get("emotion").and_then(|x| x.as_str()).unwrap_or("neutral").to_string();
            let audio_path = v.get("audio_path").and_then(|x| x.as_str()).unwrap_or("").to_string();
            let duration_hint = v.get("duration_hint").and_then(|x| x.as_f64()).unwrap_or(2.5) as f32;
            let display_text = v
                .get("display_text")
                .or_else(|| v.get("text"))
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string();
            Some(DaemonEvent::Speak {
                display_text,
                emotion,
                audio_path,
                duration_hint,
            })
        }
        "listening" => {
            let active = v.get("active").and_then(|b| b.as_bool()).unwrap_or(false);
            Some(DaemonEvent::Listening(active))
        }
        "keytar_mode" => {
            let mode = v.get("mode").and_then(|x| x.as_str()).unwrap_or("front");
            Some(DaemonEvent::KeytarMode(KeytarMode::from_str(mode)))
        }
        "studio_camera" => {
            let yaw = v.get("yaw").and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
            let pitch = v.get("pitch").and_then(|x| x.as_f64()).unwrap_or(0.08) as f32;
            let dist = v.get("dist").and_then(|x| x.as_f64()).unwrap_or(2.05) as f32;
            Some(DaemonEvent::StudioCamera { yaw, pitch, dist })
        }
        "studio_physics" => {
            let def = PhysicsParams::default();
            let get_f = |k: &str, d: f32| v.get(k).and_then(|x| x.as_f64()).map(|x| x as f32).unwrap_or(d);
            let get_b = |k: &str, d: bool| v.get(k).and_then(|x| x.as_bool()).unwrap_or(d);
            let p = PhysicsParams {
                enabled: get_b("enabled", def.enabled),
                kp: get_f("kp", def.kp),
                kd: get_f("kd", def.kd),
                torque_limit: get_f("torque_limit", def.torque_limit),
                gravity: get_f("gravity", def.gravity),
                body_mass: get_f("body_mass", def.body_mass),
                keytar_mass: get_f("keytar_mass", def.keytar_mass),
                floor_friction: get_f("floor_friction", def.floor_friction),
                solref_tc: get_f("solref_tc", def.solref_tc),
                show_floor: get_b("show_floor", def.show_floor),
                show_com: get_b("show_com", def.show_com),
                show_forces: get_b("show_forces", def.show_forces),
                show_skeleton: get_b("show_skeleton", def.show_skeleton),
                show_colliders: get_b("show_colliders", def.show_colliders),
            }
            .sanitized();
            Some(DaemonEvent::StudioPhysics(p))
        }
        "studio_impulse" => {
            let kind = v.get("kind").and_then(|x| x.as_str()).unwrap_or("drop").to_string();
            let magnitude = v.get("magnitude").and_then(|x| x.as_f64()).unwrap_or(1.0) as f32;
            Some(DaemonEvent::StudioImpulse { kind, magnitude })
        }
        "motion" => MotionClip::from_json_value(&v).map(DaemonEvent::Motion),
        _ => None,
    }
}

pub struct DaemonClient {
    api_base_url: String,
    tx: Sender<DaemonEvent>,
    rx: Receiver<DaemonEvent>,
}

impl DaemonClient {
    pub fn try_recv(&self) -> Option<DaemonEvent> {
        self.rx.try_recv().ok()
    }

    pub fn connect(ws_url: String, api_base_url: String) -> Self {
        let (tx, rx) = mpsc::channel();
        let ws_tx = tx.clone();
        std::thread::Builder::new()
            .name("iroha-ws".into())
            .spawn(move || {
                loop {
                    match tungstenite::connect(&ws_url) {
                        Ok((mut socket, _)) => {
                            let _ = ws_tx.send(DaemonEvent::WsConnected(true));
                            loop {
                                match socket.read() {
                                    Ok(Message::Text(txt)) => {
                                        if let Some(ev) = parse_ws_message(txt.as_str()) {
                                            let _ = ws_tx.send(ev);
                                        }
                                    }
                                    Ok(Message::Ping(p)) => {
                                        let _ = socket.send(Message::Pong(p));
                                    }
                                    Ok(Message::Close(_)) => break,
                                    Ok(_) => {}
                                    Err(_) => break,
                                }
                            }
                            let _ = ws_tx.send(DaemonEvent::WsConnected(false));
                        }
                        Err(_) => {
                            let _ = ws_tx.send(DaemonEvent::WsConnected(false));
                        }
                    }
                    std::thread::sleep(Duration::from_millis(2500));
                }
            })
            .ok();

        Self {
            api_base_url: api_base_url.trim_end_matches('/').to_string(),
            tx,
            rx,
        }
    }

    pub fn drain_events(&self) -> Vec<DaemonEvent> {
        let mut out = Vec::new();
        while let Ok(ev) = self.rx.try_recv() {
            out.push(ev);
        }
        out
    }

    pub fn send_chat(&self, message: String) {
        let url = format!("{}/chat", self.api_base_url);
        let tx = self.tx.clone();
        std::thread::spawn(move || {
            let body = serde_json::json!({
                "message": message,
                "speak": true,
                "desktop_notify": false,
            });
            let payload = serde_json::to_string(&body).unwrap_or_else(|_| "{}".into());
            let res = ureq::post(&url)
                .config()
                .timeout_global(Some(Duration::from_secs(95)))
                .build()
                .header("Content-Type", "application/json")
                .send(payload.as_bytes());
            match res {
                Ok(resp) if resp.status().as_u16() < 400 => {
                    let _ = tx.send(DaemonEvent::ChatReplyDone { ok: true, error: None });
                }
                Ok(resp) => {
                    let _ = tx.send(DaemonEvent::ChatReplyDone {
                        ok: false,
                        error: Some(format!("HTTP {}", resp.status().as_u16())),
                    });
                }
                Err(e) => {
                    let _ = tx.send(DaemonEvent::ChatReplyDone {
                        ok: false,
                        error: Some(e.to_string()),
                    });
                }
            }
        });
    }

    pub fn start_voice(&self) {
        let url = format!("{}/voice/start", self.api_base_url);
        let tx = self.tx.clone();
        std::thread::spawn(move || {
            let res = ureq::post(&url)
                .config()
                .timeout_global(Some(Duration::from_secs(10)))
                .build()
                .header("Content-Type", "application/json")
                .send(b"{}".as_slice());
            match res {
                Ok(resp) if resp.status().as_u16() < 400 => {
                    let _ = tx.send(DaemonEvent::VoiceActionDone {
                        active: true,
                        ok: true,
                        error: None,
                    });
                }
                Ok(resp) => {
                    let _ = tx.send(DaemonEvent::VoiceActionDone {
                        active: false,
                        ok: false,
                        error: Some(format!("HTTP {}", resp.status().as_u16())),
                    });
                }
                Err(e) => {
                    let _ = tx.send(DaemonEvent::VoiceActionDone {
                        active: false,
                        ok: false,
                        error: Some(e.to_string()),
                    });
                }
            }
        });
    }

    pub fn stop_voice(&self) {
        let url = format!("{}/voice/stop", self.api_base_url);
        let tx = self.tx.clone();
        std::thread::spawn(move || {
            let payload = serde_json::to_string(&serde_json::json!({
                "auto_chat": true,
                "speak": true,
            }))
            .unwrap_or_else(|_| "{}".into());
            let res = ureq::post(&url)
                .config()
                .timeout_global(Some(Duration::from_secs(95)))
                .build()
                .header("Content-Type", "application/json")
                .send(payload.as_bytes());
            match res {
                Ok(resp) if resp.status().as_u16() < 400 => {
                    let _ = tx.send(DaemonEvent::VoiceActionDone {
                        active: false,
                        ok: true,
                        error: None,
                    });
                }
                Ok(resp) => {
                    let _ = tx.send(DaemonEvent::VoiceActionDone {
                        active: false,
                        ok: false,
                        error: Some(format!("HTTP {}", resp.status().as_u16())),
                    });
                }
                Err(e) => {
                    let _ = tx.send(DaemonEvent::VoiceActionDone {
                        active: false,
                        ok: false,
                        error: Some(e.to_string()),
                    });
                }
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_daemon_ws_messages() {
        assert!(matches!(
            parse_ws_message(r#"{"type":"workspace_busy","busy":true}"#),
            Some(DaemonEvent::WorkspaceBusy(true))
        ));
        assert!(matches!(
            parse_ws_message(r#"{"type":"set_state","state":"DOCKED"}"#),
            Some(DaemonEvent::SetState(AvatarStateCmd::Docked))
        ));
        assert!(matches!(
            parse_ws_message(r#"{"type":"listening","active":true}"#),
            Some(DaemonEvent::Listening(true))
        ));
        assert!(matches!(
            parse_ws_message(r#"{"type":"keytar_mode","mode":"back"}"#),
            Some(DaemonEvent::KeytarMode(KeytarMode::Back))
        ));
        match parse_ws_message(
            r#"{"type":"speak","text":"hello","display_text":"你好","emotion":"happy","audio_path":"/tmp/a.wav","duration_hint":3.2}"#,
        ) {
            Some(DaemonEvent::Speak { display_text, emotion, audio_path, duration_hint }) => {
                assert_eq!(display_text, "你好");
                assert_eq!(emotion, "happy");
                assert_eq!(audio_path, "/tmp/a.wav");
                assert!((duration_hint - 3.2).abs() < 1e-4);
            }
            other => panic!("unexpected: {:?}", other),
        }
        match parse_ws_message(
            r#"{"type":"motion","intent":"wave","fps":24,"bone_names":["Head"],"frames":[{"p":[0,0,0],"y":0.0,"b":[0,0,0,1]}]}"#,
        ) {
            Some(DaemonEvent::Motion(clip)) => {
                assert_eq!(clip.intent, "wave");
                assert_eq!(clip.frames.len(), 1);
            }
            other => panic!("unexpected: {:?}", other),
        }
    }
}
