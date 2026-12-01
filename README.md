# CHIMERA Custom Fork (`chimera-vocal-synth-custom`)

> 이 저장소는 [`jamesondh/chimera-vocal-synth`](https://github.com/jamesondh/chimera-vocal-synth)를 포크하여 **순수 물리 기반 성도·성대 모델(FDTD)을 인체 해부학적으로 대폭 확장**하고, **실제 사람 음성에 물리 파라미터를 자동 피팅하는 보이스 클로닝 파이프라인(`tune_voice.py`)** 및 **3D 자동 쇼 생성 파이프라인(`auto_show.py`)**을 추가한 커스텀 버전입니다.
>
> 모든 신규 물리 확장 블록은 기본값(`Option::None` / default)에서 **기존 업스트림 CHIMERA와 비트 단위(bit-exact) 100% 하위 호환**됩니다.

---

## 기존 버전(Upstream) 대비 주요 변경점

| 영역 | 기존 CHIMERA (Upstream) | 커스텀 버전 (`chimera-vocal-synth-custom`) |
| --- | --- | --- |
| **성도·성대 물리 엔진 (`crates/chimera-engine`)** | 기본 폐–성대–단일 성도–비강 FDTD 모델 | **13개 인체 해부학·유체역학 물리 확장 블록** 추가 (후처리 EQ/샘플/신경망 없이 100% 순수 물리) |
| **가창 표현·한국어 발음 (`crates/chimera-gestures`)** | 노트 단위 기본 발음 및 평탄한 pitch/breath | **레가토 호흡 연결(`expression`)**, 연속 **`f0_curve` / `pressure_curve`**, 한국어 **경음(`ㄲ,ㄸ,ㅃ,ㅉ,ㅆ`) 물리 발성** |
| **자동 보이스 클로닝 (`tune_voice.py`)** | 없음 (수동 프리셋 튜닝) | Clean 보컬 오디오에서 정상 모음 프로브 자동 추출 후 **4-도메인(스펙트럼·포만트·성대 기울기·파형) 병렬 자동 피팅** |
| **3D 노래 쇼 생성 (`auto_show.py`)** | 수동 제작된 사전 렌더 쇼 재생 | 로컬 오디오 파일(`--audio`) → Demucs 보컬 분리 + Whisper 가사/타이밍 + pYIN 연속 F0/압력 커브 → **`chimera` 3D `.tele` 쇼 자동 생성** |
| **커스텀 보이스 신스 (`public/presets/voices.json`)** | 기본 프리셋 | 웹 UI(`+ 새 커스텀 신스 추가`) 및 `tune_voice.py`로 로컬 보이스 샘플을 자동 피팅·등록하는 커스텀 프리셋 스키마 지원 |

---

### 1. 추가된 13개 순수 물리 엔진 확장 (`crates/**`, 실시간 안전·무할당)

모든 확장은 `chimera-engine` FDTD 루프 내부에 실시간 안전(zero-allocation, 16/48/96 kHz, 1코어 기준 ~35.2% CPU)으로 통합되었습니다.

1. **`piriform`** — 좌우 비대칭 이상와(Piriform Fossae) 분지관 (4–5 kHz 반공진 및 고주파 음색)
2. **`larynx_ext`** — 후두전정(Epilarynx) 기하 구조 + 후두실(Ventricle) + 후두개곡(Vallecula)
3. **`glottis_ext`** — 성문 틈새(Chink) 누기, 좌우 성대 비대칭, Level-2 성도-성대 상호결합, 피치 동기 제트 난류 소음
4. **`oral_anatomy`** — 경구개/치조궁(Palatal Arch) 아치 기하, 구강전정(Oral Vestibule), 고음역(High-F0) Sundberg 턱 튜닝
5. **`wall_ext`** — 부위별 성도 벽 임피던스, 목/볼 피부 투과 방사(Skin Radiation), 점성·열 손실
6. **`radiation_ext`** — 구형 두부 회절 배플(Spherical Head Baffle), 입술 방사 임피던스 스케일링, 비공(Nostril) 경로 지연
7. **`nasal_ext`** — 다중 부비동(상악동·접형동·전두동) 분지 공명 및 화자별 비강 프로파일
8. **`register_ext`** — F0 연동 흉성↔두성(M1↔M2) 성구 생체역학 및 LF 복귀 위상($T_a$)
9. **`tongue_ext`** — 변형 가능한 유체정역학 타원체 혀(Hydrostat Tongue), 3D 단면적 지수 $\beta$, 설하강(Sublingual Cavity)
10. **`artic_cal`** — 화자별 이방성 조음 공간, Maeda(1990) 조음 축 시너지, 양순 폐쇄 게이트, 고음 `copertura` 보정
11. **`aero_loss`** — 수동형 Foster-1 $\sqrt{\omega}$ 고주파 점성·열 감쇠, 후두전정 테이퍼/플레어 혼, 성문 유로 공기역학
12. **`tract_profile`** — Story(2005)/Schroeder-Mermelstein 3D 성도 단면적 공간 로그-면적 모드(`c1..c8`, `s1..s2`, `lip_area_scale`)
13. **`mucosal_wave`** — Titze(1988) F0-잠금 2-마진 수직 점막파(Mucosal Wave) 성대(`F0 오차 <0.04%`), $C^1$ Hermite 폐쇄 복귀, 동적 수렴/발산 `k_ex` 압력 회복

### 2. 가창 표현 및 한국어 발음 개선 (`R13`)

- **`expression` (레가토 브리징)**: 음절·노트 경계의 인위적인 끊김을 줄이는 호흡/성대 연결 및 압력 보간
- **연속 `f0_curve` / `pressure_curve`**: 고정 음정이 아닌 실제 가창의 비브라토·포르타멘토·다이내믹스를 FDTD 구동 입력으로 직접 반영
- **한국어 경음(`ㄲ, ㄸ, ㅃ, ㅉ, ㅆ`)**: 긴장성 성문 폐쇄와 높은 성문하압 축적을 반영한 물리 발성

### 3. 정량적 성능 변화 (실제 사람 보컬 6개 정상 모음 프로브 기준, 순수 물리·무보정)

| 지표 | Baseline (기존 엔진) | Custom Fork (13개 물리 확장 적용) | 개선 폭 |
| --- | ---: | ---: | ---: |
| **Composite Loss** | `30.7659` | **`21.4590`** | **`-30.3%`** (`-9.31`) |
| **MCD (dB)** | `14.121` | **`10.403`** | `-3.72 dB` |
| **MR-STFT** | `0.9099` | **`0.7245`** | `-0.185` |
| **LTAS MAE (dB)** | `4.723` | **`2.633`** | `-2.09 dB` |
| **Formant F1–3 Error (%)** | `20.06%` | **`15.46%`** | `-4.60%p` |
| **Glottal Tilt MAE (dB)** | `9.57` | **`5.11`** | `-4.46 dB` |
| **AF Envelope MAE (dB)** | `7.90` | **`3.88`** | `-4.02 dB` |
| **Waveform Correlation** | — | **`0.6047`** (최고 프로브 `0.850`) | — |

### 4. 현재 적용 범위 및 제한 사항

- **적용 완료**: 네이티브 `chimera-cli` (`chimera render ...`), `tune_voice.py` 자동 보이스 피팅, `auto_show.py` 3D 쇼 생성 및 웹 UI의 3D Show(`.tele`) 음향·기류·단면적 재생.
- **추후 예정**: 브라우저 실시간 연주용 WASM(`crates/chimera-wasm`)에 신규 13개 블록 바인딩 연결, 및 2D/3D 뷰어에 신규 해부학 파츠(이상와·부비동·후두실 등) 전용 와이어프레임 메쉬 시각화 추가.

### 5. 저작권 및 사용 안내 (Copyright & Usage Notice)

- 본 저장소에는 **어떠한 저작권 음원, MR, 가사, 학습 데이터, 개인 보이스 프리셋, 생성된 쇼 파일도 포함되지 않습니다** (`.gitignore`로 `out/`, `public/shows/`, `_auto_work/`, `*.wav`, `*.mp3` 등 차단, `public/presets/voices.json`은 빈 배열 `[]`로 초기화).
- `tune_voice.py` 및 `auto_show.py`는 **로컬 오디오 파일 입력(`--audio`)만 지원**하며, 본인이 권리를 보유하거나 적법한 이용 허락을 받은 오디오에만 사용해야 합니다.

---

# CHIMERA

A physical-modeling voice synthesizer in the browser. Every sound comes from a simulated
airway (lungs, vocal folds or syrinx, a branched vocal tract, lips, nose), not from samples.
The engine is Rust, compiled to WebAssembly for an AudioWorklet; the same code runs natively
for tests and the `chimera` CLI.

## Vision & scope

1. **One instrument**: a physically modeled voice (lungs, vocal folds, throat, mouth). No
   samples, no neural audio.
2. **The web app is the primary surface**: anyone should be able to make songs in it without
   an LLM's help. Mobile is the likely next surface. The plugin (CLAP/VST3/AU) still ships, but
   it's secondary.
3. **As realistic as we can make it**: the main push is to see how close the simulation gets to
   a real voice. The robotic, Vocaloid-like sound people like today stays playable as a preset
   ([#93](https://github.com/jamesondh/chimera-vocal-synth/issues/93)).
4. **Languages enter through one shared front-end design**, not one-off hacks. Each needs a
   native speaker's check and must leave English unchanged.
5. **The design language (the vector display) is settled**; the look within it can still evolve.
6. **Nothing copyrighted in git**; MIT; a deterministic, real-time-safe engine.
7. **Not now**: a DAW or sequencer, a light theme, MPE, multi-voice dialogue, translating the
   interface (the voice speaks and sings many languages; the labels stay in English).

## What it does

- **Play**: drag the tongue, lips and jaw in a live cutaway of the head; vowel pad, encoders,
  computer keyboard and Web MIDI.
- **Speak**: English text (CMUdict with a letter-to-sound fallback), Turkish text (EN/TR) or
  IPA, turned into gestures and prosody, with the gestural score and a consonant chart on screen.
  In IPA mode a notice under the box lists the symbols and marks the voice doesn't say
  (`chimera render speech` prints the same as warnings).
- **Sing**: type words and the **Sing** button sings them to a tune picked by its mood, each line
  fitted to a phrase of it (Tempo and Key on the Voice screen); **Record video** sings it again into a
  9:16 clip to share. The keys sing the same words a syllable at a time, legato or not, onto a
  pitch roll; consonants land before the beat. Lyrics can be English, Turkish (chosen with EN/TR:
  Latin script can't tell them apart), Korean (Hangul: one block per note, with Korean sound
  rules) or Russian; each language is a front end
  ([docs/language-front-ends.md](docs/language-front-ends.md)).
- **Beatbox**: pads and a step sequencer, every drum an articulatory gesture.
- **Bestiary**: songbird (two-voice syrinx), seal, alligator and elephant.
- **Duet** (`?show=<id>`): two 3D heads replay a pre-rendered song.

Male, female and child bodies blend continuously. Everything on screen animates from live
engine state: pressure in the airway, airflow, the vocal folds, spectra and formants.

## Run it

Needs Rust with the `wasm32-unknown-unknown` target, and Bun.

```sh
bun install
bun run dev        # builds the wasm, then Vite on 127.0.0.1:5317
bun run test       # wasm build, cargo test --workspace, bun test tests
```

The AudioWorklet needs a secure context, so open it on localhost or over HTTPS (for example
`tailscale serve`). Vercel builds it with `vercel.json`.

Offline renders and measurement:

```sh
cargo run --release -p chimera-cli -- render speech|text|song|notes|beatbox|creature|vowels …
cargo run --release -p chimera-cli -- diagnose       # nasal leakage, formants, bandwidths, pitch
cargo run --release -p chimera-cli -- compare csd    # against a real singer (docs/csd-comparison.md)
cargo run --release -p chimera-cli -- compare tsp    # against 23 real speakers (docs/speech-comparison.md)
bun tools/spectrogram.ts in.wav out.png
bun tools/musicxml-to-notes.ts score.mxl P1 --out p1.json   # a score's part → `render notes` melody
```

## Docs

- [docs/architecture.md](docs/architecture.md): the acoustic model (FDTD airway, sources,
  anatomy, gestures), and its [references and credits](docs/architecture.md#references-and-credits).
- [docs/rust-engine.md](docs/rust-engine.md): the engine's real-time and determinism contract,
  and the browser boundary.
- [docs/ui-redesign.md](docs/ui-redesign.md) and [docs/mockups/](docs/mockups/): the vector
  display look.
- [docs/csd-comparison.md](docs/csd-comparison.md): scoring the voice against the Children's
  Song Dataset.
- [docs/speech-comparison.md](docs/speech-comparison.md): scoring the speech against real
  speakers, phone by phone (the TSP speech database).
- [docs/russian.md](docs/russian.md): how Russian text is read, and what is approximate.
- [docs/turkish.md](docs/turkish.md): how Turkish text is read: k, g and l, ğ, stress.
- [docs/hill-climb/](docs/hill-climb/): the rules and log for tuning the voice one measured
  step at a time.

Contributing: see [CONTRIBUTING.md](CONTRIBUTING.md). Agents: see [AGENTS.md](AGENTS.md).

## License

[MIT](LICENSE). Bundled third-party files keep their own licenses: the CMU Pronouncing
Dictionary ([public/data/CMUDICT-LICENSE.txt](public/data/CMUDICT-LICENSE.txt)) and the fonts
([public/fonts/](public/fonts/)).
