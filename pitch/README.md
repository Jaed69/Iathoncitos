# Alerta Chacra pitch B-roll

Silent 47 s animation (1920x1080, 30 fps) for the hackathon pitch video, authored as a
[HyperFrames](https://hyperframes.heygen.com) composition: `index.html` (GSAP timeline, canvas grid
drawn as a pure function of time). Fonts (Fraunces, Figtree) and GSAP are vendored, so rendering
needs no network after the first `npx` fetch.

Re-render:

    cd pitch
    npx --yes hyperframes@0.10.25 check      # optional lint/layout gate
    npx --yes hyperframes@0.10.25 render -o alerta-chacra.mp4 --crf 18 -f 30

Preview: `npx hyperframes@0.10.25 preview`. Output: `alerta-chacra.mp4`.
