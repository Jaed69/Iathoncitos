# Alerta Chacra pitch video

A 64 s pitch film (1920x1080, 30 fps) with voiceover, music and sound, authored as a
[HyperFrames](https://hyperframes.heygen.com) composition: `index.html` (GSAP timeline, canvas grid
drawn as a pure function of time). Fonts (Fraunces, Figtree) and GSAP are vendored.

- **Voice:** Spanish narration generated on device with Kokoro (`ef_dora`), one file per scene in `assets/voice/`.
- **Music:** `assets/bgm/pad.mp3`, an ambient pad synthesized for this film (no third-party track).
- **Sound effects:** bundled HyperFrames effects in `assets/sfx/`.
- **Phone screens:** `assets/img/site.png`, a real screenshot of the site showing the replay of 10 August 2026.
- The temperature grid is an illustration, not model output.

Re-render:

    cd pitch
    npx --yes hyperframes@0.10.25 check      # optional lint/layout gate
    npx --yes hyperframes@0.10.25 render -o alerta-chacra.mp4 --crf 18 -f 30

Preview: `npx hyperframes@0.10.25 preview`. Output: `alerta-chacra.mp4`.
