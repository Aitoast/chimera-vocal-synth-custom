//! `chimera render …`: ports of `tools/render-{speech,text,song,beatbox,creature,vowels}.ts`.

use crate::js::{fixed, num, pad_end, pad_start};
use crate::{Ctx, FS, arg, body, body_mix, peak, repo_path, wav_name};
use chimera::analysis::lpc::{FormantOpts, estimate_formants};
use chimera::anatomy::human::{ArticKey, BodyMix, N_ARTIC};
use chimera::analysis::pitch::{YinOpts, yin_pitch};
use chimera::control::beat_player::BeatPlayer;
use chimera::control::score::Gesture;
use chimera::creatures::types::ParamRole;
use chimera::creatures::voice::CreatureVoice;
use chimera::creatures::{CREATURES, creature_by_id};
use chimera::math::{js_max, js_min, js_round, log10};
use chimera::phonetics::beatbox::{BEAT_PRESETS, BEAT_SOUNDS, BeatStep, beat_ready, parse_beat};
use chimera::phonetics::english::{EnglishG2P, Phrase};
use chimera::phonetics::ipa::{skipped_ipa, tokenize_ipa};
use chimera::phonetics::planner::{
    PhraseInput, PlanOptions, plan_phrases, plan_utterance, vowel_table,
};
use chimera::phonetics::sing::{
    LegatoFrom, NoteOnOptions, SongOptions, SungNote, midi_to_hz, plan_note_off, plan_note_on,
    plan_song,
};
use chimera::phonetics::songs::DEMO_SONGS;
use chimera::phonetics::mandarin::{MandarinLexicon, is_han};
use chimera::phonetics::syllables::{Lang, lyrics_in, lyrics_to_syllables};
use chimera::phonetics::turkish;
use chimera::phonetics::{Intonation, Plan, Syllable};
use chimera::sources::glottis::{GlottisExtConfig, MucosalWaveConfig, RegisterExtConfig};
use chimera::voice::human_airway::{AeroLossConfig, AirwayExtensions, LarynxExtConfig, NasalExtConfig, OralAnatomyConfig, PiriformConfig, RadiationExtConfig, TongueExtConfig, TractProfileConfig, WallExtConfig};
use chimera::voice::human_voice::{ArticCalConfig, ExpressionConfig, GlottisOverride, HumanVoice, ResonanceBias, SCOPE_POINTS, SourcePatch, VoiceTelemetry};
use std::io::Read;
use std::time::Instant;

/// Render `out.len()` samples in 128-sample blocks, as the tools did.
fn render_blocks(v: &mut HumanVoice, out: &mut [f32]) {
    for block in out.chunks_mut(128) {
        v.render(block);
    }
}

/// The CMU dictionary (`public/data/cmudict.txt.gz`) loaded into a G2P.
pub fn g2p() -> Result<EnglishG2P, String> {
    let path = repo_path("public/data/cmudict.txt.gz");
    let gz = std::fs::read(&path).map_err(|e| format!("{path}: {e}"))?;
    let mut text = String::new();
    flate2::read::GzDecoder::new(&gz[..])
        .read_to_string(&mut text)
        .map_err(|e| format!("{path}: {e}"))?;
    let mut g = EnglishG2P::new();
    g.load_dict(&text);
    Ok(g)
}

/// The Mandarin front end's lexicon (public/data/mandarin.txt.gz, from tools/build-mandarin.ts).
pub fn zh() -> Result<MandarinLexicon, String> {
    let path = repo_path("public/data/mandarin.txt.gz");
    let gz = std::fs::read(&path).map_err(|e| format!("{path}: {e}"))?;
    let mut text = String::new();
    flate2::read::GzDecoder::new(&gz[..]).read_to_string(&mut text).map_err(|e| format!("{path}: {e}"))?;
    let mut l = MandarinLexicon::new();
    l.load(&text);
    Ok(l)
}

/// Lyrics → syllables through every built-in front end, Latin script read as `lang` (the Mandarin
/// lexicon only when needed).
pub fn sung_lyrics(text: &str, lang: Lang) -> Result<Vec<Syllable>, String> {
    let g = g2p()?;
    let lex = if text.chars().any(is_han) { zh()? } else { MandarinLexicon::new() };
    Ok(lyrics_in(text, &g, &lex, lang))
}

/// A file name from a song's name: letters of any script, everything else as one "-".
/// (Only a-z counted, so "Ночной ветер" was written to "--male.wav".)
fn slug(name: &str) -> String {
    let mut out = String::new();
    let mut run = false;
    for c in name.to_lowercase().chars() {
        if c.is_alphabetic() {
            out.push(c);
            run = false;
        } else if !run {
            out.push('-');
            run = true;
        }
    }
    out
}

#[cfg(test)]
mod slug_tests {
    #[test]
    fn a_song_named_in_another_script_keeps_its_name() {
        assert_eq!(super::slug("Twinkle, twinkle"), "twinkle-twinkle");
        assert_eq!(super::slug("Ночной ветер"), "ночной-ветер");
    }
}

fn ms_since(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

/// Mark list `ipa@t` as render-speech printed it.
fn mark_line(marks: &[(f64, String)]) -> String {
    marks
        .iter()
        .map(|(t, l)| format!("{l}@{}", fixed(*t, 3)))
        .collect::<Vec<_>>()
        .join(" ")
}

/// IPA utterances through the planner. `render speech <out> ["ˈɑpɑ / ˈɑbɑ"] [body]`
pub fn speech(ctx: &Ctx, a: &[String]) -> Result<(), String> {
    let name = arg(a, 0, "out/speech");
    let text = arg(a, 1, "ˈɑpɑ");
    let body_name = arg(a, 2, "male");
    let b = body(body_name)?;
    let f0 = match body_name {
        "female" => 200.0,
        "child" => 250.0,
        _ => 110.0,
    };
    let mut voice = HumanVoice::new(FS, b, 2);
    voice.set_source(&SourcePatch::f0(f0));
    let mut marks: Vec<(f64, String)> = Vec::new();
    let mut t0 = 0.05;
    // what the engine will not say as typed, one warning line per kind on stderr (the render is unchanged)
    // (the "/" between utterances is a transcription delimiter, which skipped_ipa does not report)
    for line in skipped_ipa(&text).warnings() {
        eprintln!("warning: {line}");
    }
    for u in text.split('/').map(str::trim).filter(|u| !u.is_empty()) {
        let segs = tokenize_ipa(u);
        let plan = plan_utterance(
            &segs,
            &PlanOptions {
                body: body_name.into(),
                t0,
                f0: Some(f0),
                ..Default::default()
            },
        );
        voice.schedule(&plan.gestures);
        for s in &plan.segments {
            marks.push((s.t0, s.ipa.clone()));
        }
        t0 = plan.end + 0.35;
    }
    let total = js_round(FS * (t0 + 0.2)) as usize;
    let mut out = vec![0f32; total];
    render_blocks(&mut voice, &mut out);
    let file = wav_name(name);
    ctx.write_wav(&file, &out)?;
    println!(
        "wrote {file}  {} s  peak {}",
        fixed(total as f64 / FS, 2),
        fixed(peak(&out), 3)
    );
    println!("{}", mark_line(&marks));
    Ok(())
}

/// A sentence said by the text path: the samples and the plan.
pub struct Spoken {
    pub out: Vec<f32>,
    pub plan: Plan,
    /// the IPA `render text` prints, phrases joined by " | "
    pub shown: String,
}

/// The f0 `render text` speaks at in each body.
pub fn text_f0(body_name: &str) -> f64 {
    match body_name {
        "female" => 205.0,
        "child" => 250.0,
        _ => 112.0,
    }
}

/// Say `text` the way `render text` does: CMUdict G2P, the phrase planner from t0 = 50 ms, the
/// body's speaking f0, 300 ms of tail. `chimera compare tsp` measures exactly these renders.
pub fn say(g: &EnglishG2P, text: &str, body_name: &str) -> Result<Spoken, String> {
    say_phrases(&g.to_phrases(text), body_name)
}

/// Say phrases from any G2P the way `render text` does (see [`say`]).
pub fn say_phrases(phrases: &[Phrase], body_name: &str) -> Result<Spoken, String> {
    let b = body(body_name)?;
    let f0 = text_f0(body_name);
    let shown: Vec<String> = phrases
        .iter()
        .map(|p| {
            let s: String = p
                .segments
                .iter()
                .map(|s| format!("{}{}", if s.stress == Some(1) { "ˈ" } else { "" }, s.ipa))
                .collect();
            s + if p.intonation == Intonation::Question {
                "?"
            } else {
                ""
            }
        })
        .collect();
    let mut voice = HumanVoice::new(FS, b, 2);
    voice.set_source(&SourcePatch::f0(f0));
    let inputs: Vec<PhraseInput> = phrases
        .iter()
        .map(|p| PhraseInput {
            segments: p.segments.clone(),
            intonation: Some(p.intonation),
            pause: Some(p.pause),
        })
        .collect();
    let plan = plan_phrases(
        &inputs,
        &PlanOptions {
            body: body_name.into(),
            t0: 0.05,
            f0: Some(f0),
            ..Default::default()
        },
    );
    voice.schedule(&plan.gestures);
    let total = js_round(FS * (plan.end + 0.3)) as usize;
    let mut out = vec![0f32; total];
    render_blocks(&mut voice, &mut out);
    Ok(Spoken { out, plan, shown: shown.join(" | ") })
}

/// English text through G2P and the phrase planner. `render text <out> ["Text."] [body]`
pub fn text(ctx: &Ctx, a: &[String]) -> Result<(), String> {
    let name = arg(a, 0, "out/text");
    let text = arg(a, 1, "Hello world.");
    let body_name = arg(a, 2, "male");
    let g = g2p()?;
    let t = Instant::now();
    let s = say(&g, text, body_name)?;
    let ms = ms_since(t);
    println!("{}", s.shown);
    let file = wav_name(name);
    ctx.write_wav(&file, &s.out)?;
    println!(
        "wrote {file}  {} s, rendered in {} ms",
        fixed(s.out.len() as f64 / FS, 2),
        fixed(ms, 0)
    );
    Ok(())
}

/// Turkish text through its spelling rules and the phrase planner.
/// `render turkish <out> ["Türkçe metin."] [body]`
pub fn turkish(ctx: &Ctx, a: &[String]) -> Result<(), String> {
    let name = arg(a, 0, "out/turkish");
    let text = arg(a, 1, "Merhaba, nasılsın?");
    let body_name = arg(a, 2, "male");
    let s = say_phrases(&turkish::to_phrases(text), body_name)?;
    println!("{}", s.shown);
    let file = wav_name(name);
    ctx.write_wav(&file, &s.out)?;
    println!("wrote {file}  {} s", fixed(s.out.len() as f64 / FS, 2));
    Ok(())
}

/// The demo songs, and a live-style key sequence. `render song [outdir] [body]`
pub fn song(ctx: &Ctx, a: &[String]) -> Result<(), String> {
    let out_dir = arg(a, 0, "out/song");
    let body_name = arg(a, 1, "male");
    let b = body(body_name)?;
    let g = g2p()?;
    let syl_text = |syl: &[Syllable]| {
        syl.iter()
            .map(|s| s.text.as_str())
            .collect::<Vec<_>>()
            .join(" ")
    };

    for song in DEMO_SONGS {
        let syl = lyrics_to_syllables(song.lyrics, &g);
        let octave = match body_name {
            "female" => song.octave.female,
            "child" => song.octave.child,
            _ => song.octave.male,
        };
        let shift = octave * 12.0;
        let notes: Vec<SungNote> = song
            .notes
            .iter()
            .enumerate()
            .map(|(i, n)| SungNote {
                midi: n[0] + shift,
                beats: n[1],
                syl: syl[i % syl.len()].clone(),
            })
            .collect();
        let mut v = HumanVoice::new(FS, b, 2);
        v.set_source(&SourcePatch {
            f0: Some(midi_to_hz(notes[0].midi)),
            voiced: Some(true),
            pressure: Some(9.0),
            tension: Some(0.55),
            ..Default::default()
        });
        let plan = plan_song(
            &notes,
            &SongOptions {
                body: body_name.into(),
                bpm: song.bpm,
                t0: 0.3,
                vibrato: 35.0,
                ..Default::default()
            },
        );
        v.schedule(&plan.gestures);
        let n = js_round(FS * (plan.end + 0.4)) as usize;
        let mut out = vec![0f32; n];
        render_blocks(&mut v, &mut out);
        ctx.write_wav(
            &format!("{out_dir}/{}-{body_name}.wav", slug(song.name)),
            &out,
        )?;
        println!(
            "{}: {} s, peak {}, syllables {}",
            song.name,
            fixed(n as f64 / FS, 1),
            fixed(peak(&out), 3),
            syl_text(&syl)
        );
    }

    // live-style: key presses with gaps and one legato pair, as the keyboard would send them
    let syl = lyrics_to_syllables("hello there my friend", &g);
    let mut v = HumanVoice::new(FS, b, 2);
    v.set_source(&SourcePatch {
        f0: Some(130.0),
        voiced: Some(true),
        pressure: Some(9.0),
        ..Default::default()
    });
    let keys: [(f64, f64, f64); 4] = [
        (0.2, 0.55, 57.0),
        (0.6, 1.0, 59.0),
        (1.1, 1.8, 62.0),
        (1.75, 2.6, 60.0),
    ]; // (down, up, midi)
    let n = js_round(FS * 3.0) as usize;
    let mut out = vec![0f32; n];
    let mut tag = 2.0;
    struct Held {
        syl: Syllable,
        midi: f64,
        tag: f64,
    }
    let mut held: Option<Held> = None;
    // (t, on, midi, key index), sorted by time (stable, as Array.sort)
    let mut events: Vec<(f64, bool, f64, usize)> = keys
        .iter()
        .enumerate()
        .flat_map(|(i, &(d, u, m))| [(d, true, m, i), (u, false, m, i)])
        .collect();
    events.sort_by(|x, y| x.0.total_cmp(&y.0));
    let mut e = 0;
    for block in out.chunks_mut(128) {
        let now = v.clock;
        while e < events.len() && events[e].0 <= now {
            let (_, on, m, i) = events[e];
            e += 1;
            let shift = |gs: Vec<Gesture>| -> Vec<Gesture> {
                gs.into_iter()
                    .map(|g| Gesture {
                        t0: g.t0 + now + 0.006,
                        t1: g.t1 + now + 0.006,
                        ..g
                    })
                    .collect()
            };
            if on {
                let s = &syl[i];
                if let Some(h) = &held {
                    v.release(h.tag);
                    v.release(h.tag + 1.0);
                }
                let legato_from = held.as_ref().map(|h| LegatoFrom {
                    syl: h.syl.clone(),
                    midi: h.midi,
                });
                let gs = shift(plan_note_on(
                    s,
                    m,
                    &NoteOnOptions {
                        body: body_name.into(),
                        vibrato: 35.0,
                        tag,
                        legato_from,
                    },
                ));
                v.schedule(&gs);
                held = Some(Held {
                    syl: s.clone(),
                    midi: m,
                    tag,
                });
                tag += 2.0;
            } else if let Some(h) = held.take_if(|h| h.midi == m) {
                v.release(h.tag);
                v.release(h.tag + 1.0);
                let gs = shift(plan_note_off(&h.syl, h.midi, body_name.into()));
                v.schedule(&gs);
            }
        }
        v.render(block);
    }
    ctx.write_wav(&format!("{out_dir}/live-{body_name}.wav"), &out)?;
    println!("live: syllables {}", syl_text(&syl));
    Ok(())
}

/// Articulator tracks are sampled at this rate (Hz): 480 samples at 48 kHz.
const ARTIC_RATE: usize = 100;

/// Telemetry frames (`--tele`) are taken every `TELE_HOP` samples: the live app's cadence (the
/// worklet posts one every 6 render quanta of 128), so each frame's RMS levels cover as long.
pub const TELE_HOP: usize = 768;
/// Points kept of the 256-point glottal scope in a telemetry frame (every 8th).
pub const TELE_SCOPE: usize = 32;
/// `--tele` file version (see `TeleRecorder`).
pub const TELE_VERSION: u32 = 1;

/// The voice's telemetry over time, for replaying a render in the app (two heads singing a duet).
///
/// File layout, little-endian: `b"CHTL"`, then u32 version, sampleRate, hop, frames, frameLen,
/// nArtic, nPh, nOr, nScope, then f32 bodyFemale, bodyChild (48 bytes in all); then `frames`
/// frames of `frameLen` f32s. A frame is the wasm telemetry block's fields in its order
/// (crates/chimera-wasm `engine_telemetry`): phLen, orLen, velumPort, f0, voicing, pLung, outRms,
/// noiseLevel, noiseNode, gate, clock, then artic, phAreas, orAreas, pressureRms (nPh+nOr),
/// flow (nPh+nOr), glottalArea (nScope), glottalFlow (nScope); no gesture labels.
/// Frame i is the state at sample i·hop (frame 0 before any sound); its RMS levels cover the hop
/// before it. A last partial hop gets no frame.
struct TeleRecorder {
    t: VoiceTelemetry,
    data: Vec<f32>,
    frames: u32,
    n_ph: usize,
    n_or: usize,
}

impl TeleRecorder {
    fn new(v: &mut HumanVoice) -> Self {
        let mut r = TeleRecorder { t: VoiceTelemetry::default(), data: Vec::new(), frames: 0, n_ph: 0, n_or: 0 };
        v.telemetry(&mut r.t);
        r.n_ph = r.t.ph_areas.len();
        r.n_or = r.t.or_areas.len();
        r.push_current();
        r
    }

    fn frame_len(&self) -> usize {
        11 + N_ARTIC + 3 * (self.n_ph + self.n_or) + 2 * TELE_SCOPE
    }

    fn snap(&mut self, v: &mut HumanVoice) -> Result<(), String> {
        v.telemetry(&mut self.t);
        if self.t.ph_areas.len() != self.n_ph || self.t.or_areas.len() != self.n_or {
            return Err("the airway's section count changed during the render".into());
        }
        self.push_current();
        Ok(())
    }

    fn push_current(&mut self) {
        let t = &self.t;
        let d = &mut self.data;
        d.extend([t.ph_len, t.or_len, t.velum_port, t.f0, t.voicing, t.p_lung, t.out_rms, t.noise_level, t.noise_node as f64, t.gate, t.clock].map(|x| x as f32));
        for arr in [&t.artic, &t.ph_areas, &t.or_areas, &t.pressure_rms, &t.flow] {
            d.extend_from_slice(arr);
        }
        let step = SCOPE_POINTS / TELE_SCOPE;
        for arr in [&t.glottal_area, &t.glottal_flow] {
            d.extend((0..TELE_SCOPE).map(|i| arr[i * step]));
        }
        self.frames += 1;
        debug_assert_eq!(self.data.len(), self.frames as usize * self.frame_len());
    }

    fn bytes(&self, body: BodyMix) -> Vec<u8> {
        let mut b = Vec::with_capacity(48 + 4 * self.data.len());
        b.extend_from_slice(b"CHTL");
        for x in [TELE_VERSION, FS as u32, TELE_HOP as u32, self.frames, self.frame_len() as u32, N_ARTIC as u32, self.n_ph as u32, self.n_or as u32, TELE_SCOPE as u32] {
            b.extend_from_slice(&x.to_le_bytes());
        }
        for x in [body.female as f32, body.child as f32] {
            b.extend_from_slice(&x.to_le_bytes());
        }
        for x in &self.data {
            b.extend_from_slice(&x.to_le_bytes());
        }
        b
    }
}

/// Render like `render_blocks`, recording the articulators every `ARTIC_RATE`th of a second
/// (`artic`: frame i is the state at i / ARTIC_RATE s, plus one at the end) and/or the telemetry
/// every `TELE_HOP` samples (`tele`). The two cadences are independent; taking telemetry is the
/// only thing that resets its RMS levels. The voice runs sample by sample, so the sound is the
/// same either way.
fn render_tracked(v: &mut HumanVoice, out: &mut [f32], artic: bool, tele: bool) -> Result<(Vec<Vec<f64>>, Option<TeleRecorder>), String> {
    let a_hop = FS as usize / ARTIC_RATE;
    let frame = |v: &HumanVoice| ArticKey::ALL.iter().map(|k| js_round(v.artic.x.get(*k) * 1e4) / 1e4).collect();
    let mut frames = if artic { vec![frame(v)] } else { Vec::new() };
    let mut rec = if tele { Some(TeleRecorder::new(v)) } else { None };
    let n = out.len();
    let (mut pos, mut next_a, mut next_t) = (0usize, a_hop, TELE_HOP);
    while pos < n {
        let mut end = n;
        if artic {
            end = end.min(next_a);
        }
        if tele {
            end = end.min(next_t);
        }
        render_blocks(v, &mut out[pos..end]);
        pos = end;
        if artic && (pos == next_a || pos == n) {
            frames.push(frame(v));
            next_a += a_hop;
        }
        if let Some(r) = rec.as_mut()
            && pos == next_t
        {
            r.snap(v)?;
            next_t += TELE_HOP;
        }
    }
    Ok((frames, rec))
}

/// A melody from a JSON file: `{"bpm", "lyrics", "notes": [[midi, beats], ...], "vibrato"?}`.
/// One lyric syllable per sounding note; a note with midi <= 0 is a rest, which splits the
/// melody into phrases planned separately on one voice.
/// `render notes <in.json> <out> [body] [--artic tracks.json] [--tele voice.tele]`: `--artic` also
/// writes the articulators over time (`{"rate", "body", "keys", "frames"}`), to animate a face in
/// sync; `--tele` writes the voice's whole telemetry over time (see `TeleRecorder`), which the
/// app's duet page replays on a 3D head. The melody file may give `"syllables"` (IPA
/// onset/nucleus/coda per sounding note, optional `"pitch"` bends) instead of `"lyrics"`: a
/// language front end's output (docs/language-front-ends.md).
pub fn notes(ctx: &Ctx, a: &[String]) -> Result<(), String> {
    let mut artic_out: Option<String> = None;
    let mut tele_out: Option<String> = None;
    let mut rest = Vec::new();
    let mut it = a.iter();
    while let Some(x) = it.next() {
        if x == "--artic" {
            artic_out = Some(it.next().ok_or("--artic needs a file")?.clone());
        } else if x == "--tele" {
            tele_out = Some(it.next().ok_or("--tele needs a file")?.clone());
        } else {
            rest.push(x.clone());
        }
    }
    let a = &rest[..];
    let input = a.first().ok_or("render notes <in.json> <out> [male|female|child] [--artic tracks.json] [--tele voice.tele]")?;
    let out_name = wav_name(arg(a, 1, "out/notes"));
    let body_name = arg(a, 2, "male");
    let mut b = body(body_name)?;
    let text = std::fs::read_to_string(input).map_err(|e| format!("{input}: {e}"))?;
    let j: serde_json::Value = serde_json::from_str(&text).map_err(|e| format!("{input}: {e}"))?;
    let bpm = j["bpm"].as_f64().ok_or("bpm missing")?;
    let vibrato = j["vibrato"].as_f64().unwrap_or(35.0);
    let raw: Vec<[f64; 2]> = serde_json::from_value(j["notes"].clone()).map_err(|e| format!("notes: {e}"))?;
    // "syllables" sing what a language front end wrote; otherwise the lyrics go through the front
    // ends, Latin script read as "lang" ("en", the default, or "tr")
    let syl: Vec<Syllable> = if j.get("syllables").is_some() {
        serde_json::from_value(j["syllables"].clone()).map_err(|e| format!("syllables: {e}"))?
    } else {
        let lang = match j.get("lang") {
            None => Lang::En,
            Some(l) => serde_json::from_value(l.clone()).map_err(|e| format!("lang: {e}"))?,
        };
        sung_lyrics(j["lyrics"].as_str().ok_or("lyrics missing")?, lang)?
    };
    let sounding = raw.iter().filter(|n| n[0] > 0.0).count();
    if syl.len() != sounding {
        return Err(format!("{} syllables for {sounding} notes: {}", syl.len(),
            syl.iter().map(|s| s.text.as_str()).collect::<Vec<_>>().join(" ")));
    }
    if let Some(cb) = j.get("body").and_then(|v| v.as_object()) {
        if let Some(x) = cb.get("scale").and_then(|v| v.as_f64()) {
            b.scale = x.clamp(0.62, 1.25);
        }
        if let Some(x) = cb.get("pharynx").and_then(|v| v.as_f64()) {
            b.pharynx = x.clamp(0.68, 1.25);
        }
        if let Some(x) = cb.get("tongue_radius").and_then(|v| v.as_f64()) {
            b.tongue_radius = x.clamp(1.85, 2.55);
        }
        if let Some(x) = cb.get("lip_width").and_then(|v| v.as_f64()) {
            b.lip_width = x.clamp(3.4, 5.4);
        }
        if let Some(x) = cb.get("fold_length").and_then(|v| v.as_f64()) {
            b.fold_length = x.clamp(0.28, 1.35);
        }
        if let Some(x) = cb.get("open_phase").and_then(|v| v.as_f64()) {
            b.open_phase = x.clamp(0.0, 0.35);
        }
        println!(
            "custom body: scale={} pharynx={} fold_length={} open_phase={}",
            fixed(b.scale, 3),
            fixed(b.pharynx, 3),
            fixed(b.fold_length, 3),
            fixed(b.open_phase, 3)
        );
    }
    let t0 = j["t0"].as_f64().unwrap_or(0.3);
    let beat = 60.0 / bpm;
    let oversample = if b.scale < 0.78 { 3 } else { 2 };
    let piriform = j.get("piriform").and_then(|val| val.as_object()).map(|pf| {
        let def = PiriformConfig::for_body(b);
        let cfg = PiriformConfig {
            left_len_cm: pf.get("left_len_cm").and_then(|x| x.as_f64()).unwrap_or(def.left_len_cm),
            right_len_cm: pf.get("right_len_cm").and_then(|x| x.as_f64()).unwrap_or(def.right_len_cm),
            left_area_cm2: pf.get("left_area_cm2").and_then(|x| x.as_f64()).unwrap_or(def.left_area_cm2),
            right_area_cm2: pf.get("right_area_cm2").and_then(|x| x.as_f64()).unwrap_or(def.right_area_cm2),
            tap_cm: pf.get("tap_cm").and_then(|x| x.as_f64()).unwrap_or(def.tap_cm),
            damping: pf.get("damping").and_then(|x| x.as_f64()).unwrap_or(def.damping),
        }
        .clamped();
        println!(
            "custom piriform: L=({} cm, {} cm2) R=({} cm, {} cm2) tap={} cm damping={}",
            fixed(cfg.left_len_cm, 3),
            fixed(cfg.left_area_cm2, 3),
            fixed(cfg.right_len_cm, 3),
            fixed(cfg.right_area_cm2, 3),
            fixed(cfg.tap_cm, 2),
            fixed(cfg.damping, 2),
        );
        cfg
    });
    let larynx_ext = j.get("larynx_ext").and_then(|val| val.as_object()).map(|lx| {
        let def = LarynxExtConfig::for_body(b);
        let cfg = LarynxExtConfig {
            epilarynx_len_scale: lx.get("epilarynx_len_scale").and_then(|x| x.as_f64()).unwrap_or(def.epilarynx_len_scale),
            epilarynx_area_scale: lx.get("epilarynx_area_scale").and_then(|x| x.as_f64()).unwrap_or(def.epilarynx_area_scale),
            ventricle_vol_cm3: lx.get("ventricle_vol_cm3").and_then(|x| x.as_f64()).unwrap_or(def.ventricle_vol_cm3),
            ventricle_neck_area_cm2: lx.get("ventricle_neck_area_cm2").and_then(|x| x.as_f64()).unwrap_or(def.ventricle_neck_area_cm2),
            ventricle_neck_len_cm: lx.get("ventricle_neck_len_cm").and_then(|x| x.as_f64()).unwrap_or(def.ventricle_neck_len_cm),
            vallecula_len_cm: lx.get("vallecula_len_cm").and_then(|x| x.as_f64()).unwrap_or(def.vallecula_len_cm),
            vallecula_area_cm2: lx.get("vallecula_area_cm2").and_then(|x| x.as_f64()).unwrap_or(def.vallecula_area_cm2),
            vallecula_tap_cm: lx.get("vallecula_tap_cm").and_then(|x| x.as_f64()).unwrap_or(def.vallecula_tap_cm),
            vallecula_damping: lx.get("vallecula_damping").and_then(|x| x.as_f64()).unwrap_or(def.vallecula_damping),
        }
        .clamped();
        println!(
            "custom larynx_ext: epi=({}x len, {}x area) vent=({} cm3, {} cm2, {} cm) val=({} cm, {} cm2, tap={} cm, damp={})",
            fixed(cfg.epilarynx_len_scale, 3),
            fixed(cfg.epilarynx_area_scale, 3),
            fixed(cfg.ventricle_vol_cm3, 3),
            fixed(cfg.ventricle_neck_area_cm2, 3),
            fixed(cfg.ventricle_neck_len_cm, 3),
            fixed(cfg.vallecula_len_cm, 3),
            fixed(cfg.vallecula_area_cm2, 3),
            fixed(cfg.vallecula_tap_cm, 2),
            fixed(cfg.vallecula_damping, 2),
        );
        cfg
    });
    let oral_anatomy = j.get("oral_anatomy").and_then(|val| val.as_object()).map(|oa| {
        let def = OralAnatomyConfig::default();
        let cfg = OralAnatomyConfig {
            oral_len_scale: oa.get("oral_len_scale").and_then(|x| x.as_f64()).unwrap_or(def.oral_len_scale),
            palate_height_cm: oa.get("palate_height_cm").and_then(|x| x.as_f64()).unwrap_or(def.palate_height_cm),
            oral_area_scale: oa.get("oral_area_scale").and_then(|x| x.as_f64()).unwrap_or(def.oral_area_scale),
            pharynx_area_scale: oa.get("pharynx_area_scale").and_then(|x| x.as_f64()).unwrap_or(def.pharynx_area_scale),
            tongue_x_bias: oa.get("tongue_x_bias").and_then(|x| x.as_f64()).unwrap_or(def.tongue_x_bias),
            tongue_y_bias: oa.get("tongue_y_bias").and_then(|x| x.as_f64()).unwrap_or(def.tongue_y_bias),
            jaw_bias: oa.get("jaw_bias").and_then(|x| x.as_f64()).unwrap_or(def.jaw_bias),
            vowel_space_scale: oa.get("vowel_space_scale").and_then(|x| x.as_f64()).unwrap_or(def.vowel_space_scale),
            f0_jaw_tuning: oa.get("f0_jaw_tuning").and_then(|x| x.as_f64()).unwrap_or(def.f0_jaw_tuning),
            vestibule_vol_cm3: oa.get("vestibule_vol_cm3").and_then(|x| x.as_f64()).unwrap_or(def.vestibule_vol_cm3),
        }
        .clamped();
        println!(
            "custom oral_anatomy: oral_len={}x pal_h={}cm area=(or={}x, ph={}x) tongue=({}, {}) jaw={} vspace={} f0_jaw={} vest={}cm3",
            fixed(cfg.oral_len_scale, 3),
            fixed(cfg.palate_height_cm, 3),
            fixed(cfg.oral_area_scale, 3),
            fixed(cfg.pharynx_area_scale, 3),
            fixed(cfg.tongue_x_bias, 3),
            fixed(cfg.tongue_y_bias, 3),
            fixed(cfg.jaw_bias, 3),
            fixed(cfg.vowel_space_scale, 3),
            fixed(cfg.f0_jaw_tuning, 2),
            fixed(cfg.vestibule_vol_cm3, 3),
        );
        cfg
    });
    let wall_ext = j.get("wall_ext").and_then(|val| val.as_object()).map(|wx| {
        let def = WallExtConfig::default();
        let cfg = WallExtConfig {
            pharynx_mass_scale: wx.get("pharynx_mass_scale").and_then(|x| x.as_f64()).unwrap_or(def.pharynx_mass_scale),
            pharynx_res_scale: wx.get("pharynx_res_scale").and_then(|x| x.as_f64()).unwrap_or(def.pharynx_res_scale),
            pharynx_stiff_scale: wx.get("pharynx_stiff_scale").and_then(|x| x.as_f64()).unwrap_or(def.pharynx_stiff_scale),
            oral_mass_scale: wx.get("oral_mass_scale").and_then(|x| x.as_f64()).unwrap_or(def.oral_mass_scale),
            oral_res_scale: wx.get("oral_res_scale").and_then(|x| x.as_f64()).unwrap_or(def.oral_res_scale),
            oral_stiff_scale: wx.get("oral_stiff_scale").and_then(|x| x.as_f64()).unwrap_or(def.oral_stiff_scale),
            pharynx_skin_rad: wx.get("pharynx_skin_rad").and_then(|x| x.as_f64()).unwrap_or(def.pharynx_skin_rad),
            oral_skin_rad: wx.get("oral_skin_rad").and_then(|x| x.as_f64()).unwrap_or(def.oral_skin_rad),
            viscous_scale: wx.get("viscous_scale").and_then(|x| x.as_f64()).unwrap_or(def.viscous_scale),
            viscous_omega_hz: wx.get("viscous_omega_hz").and_then(|x| x.as_f64()).unwrap_or(def.viscous_omega_hz),
        }
        .clamped();
        println!(
            "custom wall_ext: ph=({}m,{}r,{}k,rad={}) or=({}m,{}r,{}k,rad={}) visc=({}x @ {}Hz)",
            fixed(cfg.pharynx_mass_scale, 2),
            fixed(cfg.pharynx_res_scale, 2),
            fixed(cfg.pharynx_stiff_scale, 2),
            fixed(cfg.pharynx_skin_rad, 2),
            fixed(cfg.oral_mass_scale, 2),
            fixed(cfg.oral_res_scale, 2),
            fixed(cfg.oral_stiff_scale, 2),
            fixed(cfg.oral_skin_rad, 2),
            fixed(cfg.viscous_scale, 2),
            fixed(cfg.viscous_omega_hz, 0),
        );
        cfg
    });
    let radiation_ext = j.get("radiation_ext").and_then(|val| val.as_object()).map(|rx| {
        let def = RadiationExtConfig::default();
        let cfg = RadiationExtConfig {
            lip_inertance_scale: rx.get("lip_inertance_scale").and_then(|x| x.as_f64()).unwrap_or(def.lip_inertance_scale),
            lip_resistance_scale: rx.get("lip_resistance_scale").and_then(|x| x.as_f64()).unwrap_or(def.lip_resistance_scale),
            head_radius_cm: rx.get("head_radius_cm").and_then(|x| x.as_f64()).unwrap_or(def.head_radius_cm),
            baffle_strength: rx.get("baffle_strength").and_then(|x| x.as_f64()).unwrap_or(def.baffle_strength),
            nostril_delay_cm: rx.get("nostril_delay_cm").and_then(|x| x.as_f64()).unwrap_or(def.nostril_delay_cm),
            nostril_gain: rx.get("nostril_gain").and_then(|x| x.as_f64()).unwrap_or(def.nostril_gain),
        }
        .clamped();
        println!(
            "custom radiation_ext: lip=(Lr={}x, Rr={}x) head=(R={}cm, g={}) nostril=(delay={}cm, gain={}x)",
            fixed(cfg.lip_inertance_scale, 2),
            fixed(cfg.lip_resistance_scale, 2),
            fixed(cfg.head_radius_cm, 2),
            fixed(cfg.baffle_strength, 2),
            fixed(cfg.nostril_delay_cm, 2),
            fixed(cfg.nostril_gain, 2),
        );
        cfg
    });
    let nasal_ext = j.get("nasal_ext").and_then(|val| val.as_object()).map(|nx| {
        let def = NasalExtConfig::default();
        let cfg = NasalExtConfig {
            nasal_len_scale: nx.get("nasal_len_scale").and_then(|x| x.as_f64()).unwrap_or(def.nasal_len_scale),
            nasal_area_scale: nx.get("nasal_area_scale").and_then(|x| x.as_f64()).unwrap_or(def.nasal_area_scale),
            nasal_damping: nx.get("nasal_damping").and_then(|x| x.as_f64()).unwrap_or(def.nasal_damping),
            maxillary_vol_scale: nx.get("maxillary_vol_scale").and_then(|x| x.as_f64()).unwrap_or(def.maxillary_vol_scale),
            maxillary_neck_scale: nx.get("maxillary_neck_scale").and_then(|x| x.as_f64()).unwrap_or(def.maxillary_neck_scale),
            sphenoid_vol_cm3: nx.get("sphenoid_vol_cm3").and_then(|x| x.as_f64()).unwrap_or(def.sphenoid_vol_cm3),
            sphenoid_neck_area_cm2: nx.get("sphenoid_neck_area_cm2").and_then(|x| x.as_f64()).unwrap_or(def.sphenoid_neck_area_cm2),
            frontal_vol_cm3: nx.get("frontal_vol_cm3").and_then(|x| x.as_f64()).unwrap_or(def.frontal_vol_cm3),
            frontal_neck_area_cm2: nx.get("frontal_neck_area_cm2").and_then(|x| x.as_f64()).unwrap_or(def.frontal_neck_area_cm2),
        }
        .clamped();
        println!(
            "custom nasal_ext: tract=(L={}x, A={}x, damp={}x) max=(V={}x, neck={}x) sph=({}cm3, {}cm2) fr=({}cm3, {}cm2)",
            fixed(cfg.nasal_len_scale, 2),
            fixed(cfg.nasal_area_scale, 2),
            fixed(cfg.nasal_damping, 2),
            fixed(cfg.maxillary_vol_scale, 2),
            fixed(cfg.maxillary_neck_scale, 2),
            fixed(cfg.sphenoid_vol_cm3, 2),
            fixed(cfg.sphenoid_neck_area_cm2, 2),
            fixed(cfg.frontal_vol_cm3, 2),
            fixed(cfg.frontal_neck_area_cm2, 2),
        );
        cfg
    });
    let tongue_ext = j.get("tongue_ext").and_then(|val| val.as_object()).map(|tx| {
        let def = TongueExtConfig::default();
        let cfg = TongueExtConfig {
            aspect_x: tx.get("aspect_x").and_then(|x| x.as_f64()).unwrap_or(def.aspect_x),
            aspect_y: tx.get("aspect_y").and_then(|x| x.as_f64()).unwrap_or(def.aspect_y),
            back_bulge_cm: tx.get("back_bulge_cm").and_then(|x| x.as_f64()).unwrap_or(def.back_bulge_cm),
            front_bulge_cm: tx.get("front_bulge_cm").and_then(|x| x.as_f64()).unwrap_or(def.front_bulge_cm),
            blade_lift_cm: tx.get("blade_lift_cm").and_then(|x| x.as_f64()).unwrap_or(def.blade_lift_cm),
            root_bias_cm: tx.get("root_bias_cm").and_then(|x| x.as_f64()).unwrap_or(def.root_bias_cm),
            oral_area_beta: tx.get("oral_area_beta").and_then(|x| x.as_f64()).unwrap_or(def.oral_area_beta),
            pharynx_area_beta: tx.get("pharynx_area_beta").and_then(|x| x.as_f64()).unwrap_or(def.pharynx_area_beta),
            sublingual_vol_cm3: tx.get("sublingual_vol_cm3").and_then(|x| x.as_f64()).unwrap_or(def.sublingual_vol_cm3),
            sublingual_neck_area_cm2: tx.get("sublingual_neck_area_cm2").and_then(|x| x.as_f64()).unwrap_or(def.sublingual_neck_area_cm2),
        }
        .clamped();
        println!(
            "custom tongue_ext: aspect=({}x, {}y) bulge=(back={}cm, front={}cm) blade={}cm root={}cm beta=(or={}, ph={}) subl=({}cm3, {}cm2)",
            fixed(cfg.aspect_x, 2),
            fixed(cfg.aspect_y, 2),
            fixed(cfg.back_bulge_cm, 2),
            fixed(cfg.front_bulge_cm, 2),
            fixed(cfg.blade_lift_cm, 2),
            fixed(cfg.root_bias_cm, 2),
            fixed(cfg.oral_area_beta, 2),
            fixed(cfg.pharynx_area_beta, 2),
            fixed(cfg.sublingual_vol_cm3, 2),
            fixed(cfg.sublingual_neck_area_cm2, 2),
        );
        cfg
    });
    let aero_loss = if let Some(al_val) = j.get("aero_loss").filter(|v| v.is_object()) {
        let cfg: AeroLossConfig = serde_json::from_value(al_val.clone())
            .map_err(|e| format!("aero_loss: {e}"))?;
        let cfg = cfg.clamped();
        println!(
            "custom aero_loss: hf_visc=({}x @ {}Hz) epi=(inlet={}x, taper={}, flare={}) glot=(thick={}x, kin={}, kex={}, slit={}x)",
            fixed(cfg.hf_visc_gain, 2),
            fixed(cfg.hf_visc_hz, 0),
            fixed(cfg.epi_inlet_scale, 2),
            fixed(cfg.epi_taper, 2),
            fixed(cfg.epi_flare_frac, 2),
            fixed(cfg.glottis_thickness_scale, 2),
            fixed(cfg.glottis_kin, 2),
            fixed(cfg.glottis_kex, 2),
            fixed(cfg.glottis_slit_scale, 2),
        );
        Some(cfg)
    } else {
        None
    };
    let tract_profile = if let Some(tp_val) = j.get("tract_profile").filter(|v| v.is_object()) {
        let cfg: TractProfileConfig = serde_json::from_value(tp_val.clone())
            .map_err(|e| format!("tract_profile: {e}"))?;
        let cfg = cfg.clamped();
        println!(
            "custom tract_profile: c=({} {} {} {} {} {} {} {}) s=({} {}) lip_area={}x",
            fixed(cfg.c1, 2),
            fixed(cfg.c2, 2),
            fixed(cfg.c3, 2),
            fixed(cfg.c4, 2),
            fixed(cfg.c5, 2),
            fixed(cfg.c6, 2),
            fixed(cfg.c7, 2),
            fixed(cfg.c8, 2),
            fixed(cfg.s1, 2),
            fixed(cfg.s2, 2),
            fixed(cfg.lip_area_scale, 2),
        );
        Some(cfg)
    } else {
        None
    };
    let mut v = HumanVoice::new_with_config(
        FS,
        b,
        oversample,
        AirwayExtensions { piriform, larynx_ext, oral_anatomy, wall_ext, radiation_ext, nasal_ext, tongue_ext, aero_loss, tract_profile },
    );
    let first = raw.iter().find(|n| n[0] > 0.0).ok_or("no notes")?;
    let src = &j["source"];
    v.set_source(&SourcePatch {
        f0: Some(midi_to_hz(first[0])),
        voiced: Some(true),
        pressure: Some(src["pressure"].as_f64().unwrap_or(9.0)),
        tension: Some(src["tension"].as_f64().unwrap_or(0.55)),
        breathiness: src["breathiness"].as_f64(),
        roughness: src["roughness"].as_f64(),
        fry: src["fry"].as_f64(),
        vibrato_rate: src["vibrato_rate"].as_f64(),
        glide: src["glide"].as_f64(),
        brightness: src["brightness"].as_f64(),
        drift: src["drift"].as_f64(),
        ..Default::default()
    });
    if let Some(res) = j.get("resonance").and_then(|val| val.as_object()) {
        let bias = ResonanceBias {
            velum: res.get("velum").and_then(|x| x.as_f64()).unwrap_or(0.0).clamp(0.0, 0.45),
            larynx: res.get("larynx").and_then(|x| x.as_f64()).unwrap_or(0.0).clamp(-1.2, 1.2),
            epilarynx: res.get("epilarynx").and_then(|x| x.as_f64()).unwrap_or(0.0).clamp(0.0, 0.85),
            ventricular: res.get("ventricular").and_then(|x| x.as_f64()).unwrap_or(0.0).clamp(0.0, 0.6),
            lip_width: res.get("lip_width").and_then(|x| x.as_f64()).unwrap_or(0.0).clamp(-0.35, 0.35),
        };
        v.set_resonance_bias(bias);
        println!(
            "custom resonance: velum={} larynx={} epilarynx={} ventricular={} lip_width={}",
            fixed(bias.velum, 3),
            fixed(bias.larynx, 2),
            fixed(bias.epilarynx, 2),
            fixed(bias.ventricular, 2),
            fixed(bias.lip_width, 2)
        );
    }
    if let Some(gl) = j.get("glottis").and_then(|val| val.as_object()) {
        let ov = GlottisOverride {
            open_quotient: gl.get("open_quotient").and_then(|x| x.as_f64()),
            skew: gl.get("skew").and_then(|x| x.as_f64()),
            closure_sharpness: gl.get("closure_sharpness").and_then(|x| x.as_f64()),
            jitter: gl.get("jitter").and_then(|x| x.as_f64()),
            shimmer: gl.get("shimmer").and_then(|x| x.as_f64()),
            drift: gl.get("drift").and_then(|x| x.as_f64()),
        };
        v.set_glottis_override(ov);
        println!("custom glottis: {:?}", ov);
    }
    if let Some(ge) = j.get("glottis_ext").and_then(|val| val.as_object()) {
        let def = GlottisExtConfig::default();
        let cfg = GlottisExtConfig {
            opening_power: ge.get("opening_power").and_then(|x| x.as_f64()).unwrap_or(def.opening_power),
            closing_power: ge.get("closing_power").and_then(|x| x.as_f64()).unwrap_or(def.closing_power),
            chink_cm2: ge.get("chink_cm2").and_then(|x| x.as_f64()),
            fold_asymmetry: ge.get("fold_asymmetry").and_then(|x| x.as_f64()).unwrap_or(def.fold_asymmetry),
            tract_coupling: ge.get("tract_coupling").and_then(|x| x.as_f64()).unwrap_or(def.tract_coupling),
            jet_noise_gain: ge.get("jet_noise_gain").and_then(|x| x.as_f64()).unwrap_or(def.jet_noise_gain),
            jet_noise_lp_hz: ge.get("jet_noise_lp_hz").and_then(|x| x.as_f64()).unwrap_or(def.jet_noise_lp_hz),
            jet_phase_mod: ge.get("jet_phase_mod").and_then(|x| x.as_f64()).unwrap_or(def.jet_phase_mod),
        }
        .clamped();
        v.set_glottis_ext(cfg);
        println!(
            "custom glottis_ext: open_pow={} close_pow={} chink={:?} asym={} tc={} jet=({}x, {} Hz, mod={})",
            fixed(cfg.opening_power, 3),
            fixed(cfg.closing_power, 3),
            cfg.chink_cm2,
            fixed(cfg.fold_asymmetry, 3),
            fixed(cfg.tract_coupling, 3),
            fixed(cfg.jet_noise_gain, 2),
            fixed(cfg.jet_noise_lp_hz, 0),
            fixed(cfg.jet_phase_mod, 2),
        );
    }
    if let Some(re) = j.get("register_ext").and_then(|val| val.as_object()) {
        let def = RegisterExtConfig::default();
        let cfg = RegisterExtConfig {
            return_phase_ta: re.get("return_phase_ta").and_then(|x| x.as_f64()).unwrap_or(def.return_phase_ta),
            passaggio_hz: re.get("passaggio_hz").and_then(|x| x.as_f64()).unwrap_or(def.passaggio_hz),
            transition_st: re.get("transition_st").and_then(|x| x.as_f64()).unwrap_or(def.transition_st),
            reg_ta_add: re.get("reg_ta_add").and_then(|x| x.as_f64()).unwrap_or(def.reg_ta_add),
            reg_oq_shift: re.get("reg_oq_shift").and_then(|x| x.as_f64()).unwrap_or(def.reg_oq_shift),
            reg_skew_shift: re.get("reg_skew_shift").and_then(|x| x.as_f64()).unwrap_or(def.reg_skew_shift),
            reg_chink_add: re.get("reg_chink_add").and_then(|x| x.as_f64()).unwrap_or(def.reg_chink_add),
            reg_pressure_scale: re.get("reg_pressure_scale").and_then(|x| x.as_f64()).unwrap_or(def.reg_pressure_scale),
            reg_epilarynx_shift: re.get("reg_epilarynx_shift").and_then(|x| x.as_f64()).unwrap_or(def.reg_epilarynx_shift),
            reg_larynx_shift: re.get("reg_larynx_shift").and_then(|x| x.as_f64()).unwrap_or(def.reg_larynx_shift),
        }
        .clamped();
        v.set_register_ext(cfg);
        println!(
            "custom register_ext: ta={} pass={}Hz ({}st) dTa={} dOQ={} dSkew={} dChink={} dP={} dEpi={} dLar={}",
            fixed(cfg.return_phase_ta, 3),
            fixed(cfg.passaggio_hz, 0),
            fixed(cfg.transition_st, 1),
            fixed(cfg.reg_ta_add, 3),
            fixed(cfg.reg_oq_shift, 3),
            fixed(cfg.reg_skew_shift, 3),
            fixed(cfg.reg_chink_add, 4),
            fixed(cfg.reg_pressure_scale, 2),
            fixed(cfg.reg_epilarynx_shift, 2),
            fixed(cfg.reg_larynx_shift, 2),
        );
    }
    if let Some(mw_val) = j.get("mucosal_wave").filter(|v| v.is_object()) {
        let cfg: MucosalWaveConfig = serde_json::from_value(mw_val.clone())
            .map_err(|e| format!("mucosal_wave: {e}"))?;
        let cfg = cfg.clamped();
        v.set_mucosal_wave(cfg);
        println!(
            "custom mucosal_wave: lag={} upper={} eps={} knee={} c1={} h2=({}, {}rad) kex_mod={}",
            fixed(cfg.mucosal_phase_lag, 3),
            fixed(cfg.upper_amp_ratio, 2),
            fixed(cfg.margin_smooth_eps, 3),
            fixed(cfg.return_knee_ratio, 3),
            fixed(cfg.return_c1_blend, 2),
            fixed(cfg.cover_harm2_amp, 2),
            fixed(cfg.cover_harm2_phase, 2),
            fixed(cfg.conv_div_kex_mod, 2),
        );
    }
    if let Some(ac_val) = j.get("artic_cal").filter(|v| v.is_object()) {
        let cfg: ArticCalConfig = serde_json::from_value(ac_val.clone())
            .map_err(|e| format!("artic_cal: {e}"))?;
        let cfg = cfg.clamped();
        v.set_artic_cal(cfg);
        println!(
            "custom artic_cal: scale=(tbx={} tby={} jaw={} lap={} lpr={}) syn=(j2x={} b2y={} b2lpr={} b2lap={} o2e={}) cop=(@{}Hz tby={} lpr={} lap={} lar={})",
            fixed(cfg.tb_x_scale, 2),
            fixed(cfg.tb_y_scale, 2),
            fixed(cfg.jaw_scale, 2),
            fixed(cfg.lip_ap_scale, 2),
            fixed(cfg.lip_prot_scale, 2),
            fixed(cfg.jaw_to_tb_x, 2),
            fixed(cfg.back_to_tb_y, 2),
            fixed(cfg.back_to_lip_prot, 2),
            fixed(cfg.back_to_lip_ap, 2),
            fixed(cfg.open_to_epilarynx, 2),
            fixed(cfg.f0_tune_start_hz, 0),
            fixed(cfg.f0_tune_tb_y, 2),
            fixed(cfg.f0_tune_lip_prot, 2),
            fixed(cfg.f0_tune_lip_ap, 2),
            fixed(cfg.f0_tune_larynx, 2),
        );
    }
    let mut legato_gap_s = 0.0f64;
    if let Some(ex) = j.get("expression").and_then(|val| val.as_object()) {
        let def = ExpressionConfig::default();
        let cfg = ExpressionConfig {
            breath_attack_s: ex.get("breath_attack_s").and_then(|x| x.as_f64()).unwrap_or(def.breath_attack_s),
            breath_release_s: ex.get("breath_release_s").and_then(|x| x.as_f64()).unwrap_or(def.breath_release_s),
            pitch_glide_s: ex.get("pitch_glide_s").and_then(|x| x.as_f64()).unwrap_or(def.pitch_glide_s),
            legato_gap_s: ex.get("legato_gap_s").and_then(|x| x.as_f64()).unwrap_or(def.legato_gap_s),
        }
        .clamped();
        legato_gap_s = cfg.legato_gap_s;
        v.set_expression(cfg);
        println!(
            "custom expression: breath=({}s atk, {}s rel) glide={}s legato_gap={}s",
            fixed(cfg.breath_attack_s, 3),
            fixed(cfg.breath_release_s, 3),
            fixed(cfg.pitch_glide_s, 3),
            fixed(cfg.legato_gap_s, 3),
        );
    }
    if let Some(arr) = j.get("f0_curve").and_then(|val| val.as_array()) {
        let pts: Vec<(f64, f64)> = arr
            .iter()
            .filter_map(|p| {
                let a = p.as_array()?;
                Some((a.first()?.as_f64()?, a.get(1)?.as_f64()?))
            })
            .collect();
        if !pts.is_empty() {
            println!("custom f0_curve: {} points", pts.len());
            v.set_f0_curve(pts);
        }
    }
    if let Some(arr) = j.get("pressure_curve").and_then(|val| val.as_array()) {
        let pts: Vec<(f64, f64)> = arr
            .iter()
            .filter_map(|p| {
                let a = p.as_array()?;
                Some((a.first()?.as_f64()?, a.get(1)?.as_f64()?))
            })
            .collect();
        if !pts.is_empty() {
            println!("custom pressure_curve: {} points", pts.len());
            v.set_pressure_curve(pts);
        }
    }
    let (mut t, mut k, mut end) = (t0, 0usize, 0.0f64);
    let mut phrase: Vec<SungNote> = Vec::new();
    let mut start = t;
    let flush = |phrase: &mut Vec<SungNote>, start: f64, v: &mut HumanVoice, end: &mut f64| {
        if phrase.is_empty() {
            return;
        }
        let plan = plan_song(phrase, &SongOptions { body: body_name.into(), bpm, t0: start, vibrato, ..Default::default() });
        v.schedule(&plan.gestures);
        *end = js_max(*end, plan.end);
        phrase.clear();
    };
    for n in &raw {
        if n[0] > 0.0 {
            if phrase.is_empty() {
                start = t;
            }
            phrase.push(SungNote { midi: n[0], beats: n[1], syl: syl[k].clone() });
            k += 1;
        } else {
            let gap_s = n[1] * beat;
            let has_more_notes = k < syl.len();
            if legato_gap_s > 0.0 && gap_s <= legato_gap_s && !phrase.is_empty() && has_more_notes {
                if let Some(prev) = phrase.last_mut() {
                    prev.beats += n[1];
                    prev.syl.phrase_end = false;
                }
            } else {
                flush(&mut phrase, start, &mut v, &mut end);
            }
        }
        t += n[1] * beat;
    }
    flush(&mut phrase, start, &mut v, &mut end);
    let n = js_round(FS * (end + 0.4)) as usize;
    let mut out = vec![0f32; n];
    let (frames, rec) = if artic_out.is_some() || tele_out.is_some() {
        render_tracked(&mut v, &mut out, artic_out.is_some(), tele_out.is_some())?
    } else {
        render_blocks(&mut v, &mut out);
        (Vec::new(), None)
    };
    ctx.write_wav(&out_name, &out)?;
    println!("{out_name}: {} s, peak {}, {} notes", fixed(n as f64 / FS, 2), fixed(peak(&out), 3), sounding);
    if let Some(path) = &artic_out {
        let j = serde_json::json!({"rate": ARTIC_RATE, "body": body_name, "keys": ArticKey::NAMES, "frames": frames});
        std::fs::write(path, j.to_string()).map_err(|e| format!("{path}: {e}"))?;
        println!("{path}: {} frames at {ARTIC_RATE} Hz", frames.len());
    }
    if let (Some(path), Some(r)) = (&tele_out, rec) {
        std::fs::write(path, r.bytes(body_mix(body_name)?)).map_err(|e| format!("{path}: {e}"))?;
        println!("{path}: {} telemetry frames every {TELE_HOP} samples", r.frames);
    }
    Ok(())
}

/// The beatbox kit, each sound alone, and a preset pattern through the sequencer.
/// `render beatbox [outdir] [preset name | pattern] [body] [bpm] [bars]`
pub fn beatbox(ctx: &Ctx, a: &[String]) -> Result<(), String> {
    let out_dir = arg(a, 0, "out/beatbox");
    let preset_name = arg(a, 1, "Boots and cats");
    let body_name = arg(a, 2, "male");
    let b = body(body_name)?;
    let voice = || {
        let mut v = HumanVoice::new(FS, b, 2);
        v.set_articulation(&beat_ready(body_name.into()), None);
        v.set_source(&SourcePatch {
            f0: Some(100.0),
            voiced: Some(true),
            pressure: Some(8.0),
            ..Default::default()
        });
        v.set_gate(0.0);
        v
    };
    let at = |t: f64| js_round(t * FS) as usize;

    // ---- each sound alone
    let mut player = BeatPlayer::new();
    player.body = body_name.into();
    let mut rows: Vec<String> = Vec::new();
    let n = js_round(FS * 0.5) as usize;
    let mut strip = vec![0f32; js_round(FS * 0.5 * BEAT_SOUNDS.len() as f64) as usize];
    for (idx, s) in BEAT_SOUNDS.iter().enumerate() {
        let mut v = voice();
        let hit = 0.25;
        let mut gs = Vec::new();
        player.gestures(&BeatStep::new(s.id), hit, 0.15, &mut gs);
        v.schedule(&gs);
        let mut out = vec![0f32; n];
        render_blocks(&mut v, &mut out);
        let abs = |i: usize| (out[i] as f64).abs();
        // the event: its peak within [hit − 30 ms, hit + 80 ms]; onset = first sample from
        // hit − 40 ms that reaches a quarter of that peak
        let mut pk = 0.0;
        for i in at(hit - 0.03)..at(hit + 0.08) {
            pk = js_max(pk, abs(i));
        }
        let mut on = at(hit);
        for i in at(hit - 0.04)..at(hit + 0.08) {
            if abs(i) > 0.25 * pk {
                on = i;
                break;
            }
        }
        // energy before the hit (set-up noise) relative to the hit
        let mut pre = 0.0;
        for i in at(hit - 0.15)..at(hit - 0.04) {
            pre = js_max(pre, abs(i));
        }
        // what follows: level 60–150 ms after the hit (unwanted voicing shows up here)
        let mut tail = 0.0;
        for i in at(hit + 0.06)..at(hit + 0.15) {
            tail = js_max(tail, abs(i));
        }
        rows.push(format!(
            "{} {} onset {} ms  peak {}  set-up {} dB  tail {} dB  lead-in {} ms",
            pad_end(s.id, 4),
            pad_end(s.name, 13),
            pad_start(&fixed((on as f64 / FS - hit) * 1000.0, 1), 6),
            fixed(pk, 3),
            fixed(20.0 * log10(js_max(1e-6, pre) / pk), 1),
            fixed(20.0 * log10(js_max(1e-6, tail) / pk), 1),
            fixed(BeatPlayer::lead_in(s.id, body_name.into()) * 1000.0, 0),
        ));
        strip[idx * n..(idx + 1) * n].copy_from_slice(&out);
        let file: String =
            s.id.chars()
                .map(|c| if c.is_ascii_alphabetic() { c } else { '_' })
                .collect();
        ctx.write_wav(&format!("{out_dir}/{file}.wav"), &out)?;
    }
    println!("{}", rows.join("\n"));
    ctx.write_wav(&format!("{out_dir}/kit.wav"), &strip)?;

    // ---- a pattern, two bars, through the sequencer exactly as the worklet ran it
    // a preset by name, or a pattern in beat notation (with optional bpm and bar count)
    let preset = BEAT_PRESETS
        .iter()
        .find(|p| p.name.to_lowercase() == preset_name.to_lowercase());
    let (name, text, mut bpm, swing) = match preset {
        Some(p) => (p.name, p.text, p.bpm, p.swing),
        None if parse_beat(preset_name).iter().any(Option::is_some) => ("pattern", preset_name, 100.0, 0.0),
        None => (BEAT_PRESETS[0].name, BEAT_PRESETS[0].text, BEAT_PRESETS[0].bpm, BEAT_PRESETS[0].swing),
    };
    if let Some(b) = a.get(3) {
        bpm = b.parse().map_err(|_| format!("bad bpm {b:?}"))?;
    }
    let bars: f64 = match a.get(4) {
        Some(n) => n.parse().map_err(|_| format!("bad bar count {n:?}"))?,
        None => 2.0,
    };
    let mut v = voice();
    let mut seq = BeatPlayer::new();
    seq.body = body_name.into();
    seq.set_steps(&parse_beat(text));
    seq.set_tempo(bpm, swing);
    seq.start(v.clock);
    let total = js_round(
        FS * (BeatPlayer::HORIZON + bars * seq.steps().len() as f64 * seq.step_dur() + 0.3),
    ) as usize;
    let mut out = vec![0f32; total];
    for block in out.chunks_mut(128) {
        let clock = v.clock;
        seq.tick(clock, &mut |gs: &[Gesture]| v.schedule(gs));
        v.render(block);
    }
    let file = format!("{out_dir}/{}.wav", slug(name));
    ctx.write_wav(&file, &out)?;
    println!(
        "pattern \"{}\": {} s, peak {} -> {file}",
        name,
        fixed(total as f64 / FS, 2),
        fixed(peak(&out), 3)
    );
    Ok(())
}

/// A creature's sustained note and calls; level, stability and pitch.
/// `render creature [creatureId] [outdir]`
pub fn creature(ctx: &Ctx, a: &[String]) -> Result<(), String> {
    let id = arg(a, 0, "songbird");
    let out_dir = arg(a, 1, "out/creatures");
    let def = creature_by_id(id).ok_or_else(|| {
        format!(
            "unknown creature {id}; have {}",
            CREATURES
                .iter()
                .map(|c| c.id)
                .collect::<Vec<_>>()
                .join(", ")
        )
    })?;
    let mut v = CreatureVoice::new(def, FS, &[]);
    let mut out: Vec<f32> = Vec::new();
    let t = Instant::now();
    let render_for =
        |v: &mut CreatureVoice, out: &mut Vec<f32>, sec: f64| -> std::ops::Range<usize> {
            let n = js_round(sec * FS) as usize;
            let start = out.len();
            out.resize(start + n, 0.0);
            for block in out[start..].chunks_mut(128) {
                v.render(block);
            }
            start..start + n
        };
    // sustained note at the default pitch
    let pitch_param = def.params.iter().find(|p| p.role == Some(ParamRole::Pitch));
    let voices = def.param_index("voices");
    if let Some(k) = voices {
        v.set_params(&[(k, 0.0)]); // single voice for the pitch check
    }
    v.set_gate(1.0);
    let sus = render_for(&mut v, &mut out, 1.2);
    v.set_gate(0.0);
    render_for(&mut v, &mut out, 0.4);
    if let Some(k) = voices {
        v.set_params(&[(k, 0.5)]);
    }
    let mut pitch_report = String::new();
    if let Some(p) = pitch_param {
        let s = sus.start + js_round(0.6 * FS) as usize;
        let frame: Vec<f64> = out[s..s + 4096].iter().map(|&x| x as f64).collect();
        let est = yin_pitch(
            &frame,
            FS,
            YinOpts {
                min_f0: Some(js_max(20.0, p.min * 0.5)),
                max_f0: Some(js_min(12000.0, p.max * 2.0)),
                ..Default::default()
            },
        );
        pitch_report = format!(
            "target {} Hz, measured {} Hz (aperiodicity {})",
            num(p.default),
            fixed(est.f0, 1),
            fixed(est.aperiodicity, 2)
        );
    }
    for call in &def.calls {
        v.play_call_id(call.id, None, 1.0);
        let dur = call.keys[call.keys.len() - 1].t + 0.5;
        render_for(&mut v, &mut out, dur);
    }
    let ms = ms_since(t);
    let total = out.len() as f64;
    let bad = out.iter().filter(|x| !x.is_finite()).count();
    let file = format!("{out_dir}/{id}.wav");
    ctx.write_wav(&file, &out)?;
    println!(
        "{}: {} s in {} ms ({}% RT, internal {} Hz)  peak {}  non-finite {bad}",
        def.name,
        fixed(total / FS, 1),
        fixed(ms, 0),
        fixed(ms / 1000.0 / (total / FS) * 100.0, 1),
        num(v.fs),
        fixed(peak(&out), 3)
    );
    println!("  {pitch_report}");
    Ok(())
}

/// The calibrated vowels through the real-time voice; LPC formants and YIN f0 from the audio.
/// `render vowels [body] [out]`
pub fn vowels(ctx: &Ctx, a: &[String]) -> Result<(), String> {
    let body_name = arg(a, 0, "male");
    let b = body(body_name)?;
    let default_out = format!("out/vowels-{body_name}");
    let name = arg(a, 1, &default_out);
    let f0 = match body_name {
        "female" => 205.0,
        "child" => 260.0,
        _ => 110.0,
    };
    let mut voice = HumanVoice::new(FS, b, 2);
    voice.set_source(&SourcePatch::f0(f0));
    let list = ["i", "e", "ɛ", "æ", "ɑ", "ɔ", "o", "u", "ʌ", "ɝ"];
    let seg = 0.6;
    let mut out = vec![0f32; js_round(FS * seg * list.len() as f64) as usize];
    let table = &vowel_table()[body_name];
    let t = Instant::now();
    let block = 128;
    let mut pos = 0;
    'vowels: for ipa in list {
        voice.set_articulation(&table[ipa].artic, Some(true));
        let n = js_round(FS * seg) as usize;
        let mut i = 0;
        while i < n {
            let local = i as f64 / FS;
            voice.set_gate(if local < seg - 0.12 { 1.0 } else { 0.0 });
            let len = block.min(out.len() - pos);
            voice.render(&mut out[pos..pos + len]);
            pos += block;
            if pos >= out.len() {
                break 'vowels;
            }
            i += block;
        }
    }
    let ms = ms_since(t);
    let secs = out.len() as f64 / FS;
    println!(
        "{body_name}: rendered {} s in {} ms → {}% of real time; peak {}",
        fixed(secs, 1),
        fixed(ms, 0),
        fixed(ms / 1000.0 / secs * 100.0, 1),
        fixed(peak(&out), 3)
    );
    for (k, ipa) in list.iter().enumerate() {
        let c = js_round(FS * (k as f64 * seg + 0.3)) as usize;
        let frame = &out[c..c + 1536];
        let ds: Vec<f64> = (0..384)
            .map(|i| {
                (frame[4 * i] as f64
                    + frame[4 * i + 1] as f64
                    + frame[4 * i + 2] as f64
                    + frame[4 * i + 3] as f64)
                    / 4.0
            })
            .collect();
        let fm = estimate_formants(
            &ds,
            FS / 4.0,
            FormantOpts {
                order: Some(12),
                ..Default::default()
            },
        );
        let y: Vec<f64> = out[c..c + 2400].iter().map(|&x| x as f64).collect();
        let est = yin_pitch(
            &y,
            FS,
            YinOpts {
                min_f0: Some(60.0),
                ..Default::default()
            },
        );
        let reference = &table[*ipa].formants;
        let lpc: String = fm
            .iter()
            .take(3)
            .map(|f| pad_start(&fixed(f.freq, 0), 5))
            .collect();
        let model: String = reference
            .iter()
            .take(3)
            .map(|f| pad_start(&num(*f), 5))
            .collect();
        println!(
            "  {} f0={}  LPC {lpc}   model {model}",
            pad_end(ipa, 2),
            fixed(est.f0, 1)
        );
    }
    ctx.write_wav(&wav_name(name), &out)?;
    Ok(())
}
