# Caption vocabulary (controlled)

One caption per clip, in a fixed field order, comma-separated, lowercase. **I review every caption before training.**

```
<instrument>, <articulation>, <register>, <dynamics>, <key>, <BPM or "rubato">, <mood>, <room/mic>[, <extra>]
```
Example: `solo bassoon, legato phrase, low register, mezzo-piano, D minor, 72 BPM, warm, close-miked, dry room`

Rules
- Use **only** the terms below. If something isn't covered, add it here first, then use it.
- One term per field. Use "mixed" sparingly; it teaches the model nothing.
- Key = the key the phrase is in, not the piece. If unclear, write `modal` or `atonal`, never guess.
- Tempo: the metronome tempo you played to. If free time, write `rubato`.
- Never put your name, a trigger word, or a song title in a caption unless we decide to train a trigger token (see the ❓ in MORNING_REPORT).

## 1. Instrument (field 1)
| Term | Use for |
|---|---|
| `solo bassoon` | bassoon alone |
| `bassoon with reverb tail` | only when the room is part of the take |
| `contrabassoon` | if you ever record one |
| `bassoon duet (overdub)` | two bassoon layers you overdubbed |
| `bassoon and piano` | only for ensemble clips (keep them out of the first LoRA) |

General music (artist-identity LoRA): `electric guitar`, `acoustic guitar`, `electric bass`, `upright bass`, `drum kit`, `piano`, `rhodes`, `synth pad`, `synth bass`, `mandolin`, `ukulele`, `clarinet`, `lead vocal` (exclude vocals from training unless decided), `full band`, `strings`.

## 2. Articulation (field 2)
| Term | Meaning (plain English) |
|---|---|
| `legato phrase` | notes connected, tongued only at the start |
| `staccato` | short, separated notes |
| `tenuto` | full-length, lightly separated |
| `marcato` | accented, weighty notes |
| `slurred runs` | fast scale/arpeggio passages under one slur |
| `tongued runs` | fast passages, every note tongued |
| `double-tongued` | fast repeated tonguing (ta-ka) |
| `long tones` | sustained single notes |
| `crescendo swell` | one note or phrase growing louder |
| `decrescendo` | growing softer |
| `trill` | rapid alternation of two notes |
| `flutter-tongue` | rolled-R growl |
| `vibrato` / `no vibrato` | only when it's the main character of the clip |
| `glissando` / `bend` | slide between pitches |
| `multiphonic` | two or more pitches at once (extended technique) |
| `key clicks` | percussive key noise, no tone |
| `breath / air tone` | airy, unpitched sound |
| `ostinato` | short repeated figure |
| `bassline` | bassoon playing a groove bass part |

## 3. Register (field 3), bassoon
| Term | Approx. range (concert) |
|---|---|
| `low register` | Bb1–F2 (the bottom: buzzy, big) |
| `mid register` | F#2–F3 (core tenor voice) |
| `high register` | F#3–D4 (tenor/singing range) |
| `extreme high register` | Eb4 and above |
| `full range` | phrase crosses 2+ registers |

## 4. Dynamics (field 4)
`pianissimo` · `piano` · `mezzo-piano` · `mezzo-forte` · `forte` · `fortissimo` · `crescendo` · `diminuendo` · `sforzando accents`

## 5. Key (field 5)
`C major` … `B major`, `C minor` … `B minor` (use sharps: `F# minor`, `C# major`, but `Bb major`, `Eb major`, `Ab major` as written in the score; **pick one spelling per key and keep it**). Also `modal`, `chromatic`, `atonal`, `single pitch` (for long tones).

## 6. Tempo (field 6)
`<n> BPM` (to the click), or `rubato`.

## 7. Mood (field 7), pick one
`warm` · `melancholy` · `playful` · `mysterious` · `tense` · `heroic` · `tender` · `comic` · `dark` · `pastoral` · `urgent` · `calm`

## 8. Room / mic (field 8)
| Term | Meaning |
|---|---|
| `close-miked, dry room` | mic < 50 cm, treated room |
| `close-miked, live room` | close mic, room audible |
| `room mic, live room` | mic 1–3 m back |
| `stereo pair, live room` | spaced/XY pair |
| `bell-miked` / `body-miked` | if you deliberately change position |
| `stereo pair, concert hall` | stereo recording in a large hall; the reverb is part of the sound |

## 9. Extras (optional field 9)
`with breath noise` · `with page turn` (better: cut these) · `ends on fermata` · `phrase start` · `phrase ending` · `loopable`

## Bad → good
| Bad | Why | Good |
|---|---|---|
| `nice bassoon thing` | vague | `solo bassoon, legato phrase, mid register, mezzo-forte, G minor, 80 BPM, melancholy, close-miked, dry room` |
| `bassoon, loud and fast, kinda jazzy, my name` | untagged mood/key, name leaks | `solo bassoon, tongued runs, high register, forte, Bb major, 132 BPM, playful, close-miked, dry room` |
