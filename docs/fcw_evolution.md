# How our forward collision warning (FCW) evolved

Each step changed **what the model learns from**. The thread through all of it: we keep giving the model a richer and
more forward-looking training signal. Scores are the official Nexar test (AP) unless marked VN (our Vietnamese val + test
clips: 31 crashes, 338 near-misses, 450 normal). Source: the private research notes.

```mermaid
flowchart TB
    A["<b>1 · TTC rule</b> (07–11/11)<br/>Signal: how fast a car's box grows, last 0.6 s<br/>Learns: nothing, hand-written formula<br/>Looks ahead: only extrapolates growth<br/>Result: AP 0.593, near chance"]
    B["<b>2 · Model zoo</b> (11/11)<br/>Signal: crash / no crash label per clip<br/>Learns: what frames before a crash look like<br/>Best: two-frame + time horizons, AP 0.882<br/>Phone: two-frame model in Core ML (14/11)"]
    C["<b>3 · Video student, no teacher</b> (student_vits, 11/11)<br/>Signal: same crash labels<br/>Model: ViT-S, 16 frames = 2 s of video<br/>Result: AP 0.857"]
    D["<b>4 · Distilled from BADAS</b> (student_vits_kd, 12/11)<br/>Signal: + BADAS crash probability<br/><i>1 number, same window it watches</i><br/>Result: AP 0.891 (BADAS itself 0.903)"]
    E["<b>5 · Vietnamese fine-tune</b> (student_vits_kd_vn, 15/11)<br/>Signal: + VN clips labelled crash / normal<br/>The model on the phone today<br/>VN @0.9: 21% false alarms, warns 0.63 s ahead"]
    F["<b>6 · Pixel pretraining</b> (SSL, 16–17/11)<br/>Signal: fill in masked pixels, 9.8k clips<br/>Learns: what scenes look like, present only<br/>Stopped: val 0.859, no gain at our scale"]
    G["<b>7 · 3-second horizon</b> (h3n, 17–18/11)<br/>Signal: danger label moved from 1.5 s to 3 s before crash<br/>Warns 2.37 s ahead (was 1.37 s), AP 0.889<br/>Cost: false alarms 13% → 31%"]
    H["<b>8 · 3 s + Vietnamese</b> (vn_h3n, 18/11)<br/>Signal: h3n + VN clips<br/>VN @0.7: warns 2.13 s ahead<br/>Cost: 45% false alarms"]
    I["<b>9 · Predict the future scene</b> (jepa, training 20/11)<br/>Signal: BADAS's full scene summary<br/><i>768 numbers, 1 s and 2 s in the future</i><br/>Learns: where the traffic is heading, on every clip<br/>Goal: warn early without the false alarms"]

    A -->|"rules can't tell a crash from braking traffic"| B
    B -->|"two frames see too little motion"| C
    C -->|"only 1,050 labelled videos"| D
    D -->|"Nexar ≠ Vietnamese streets"| E
    E -->|"warns at the moment of collision"| G
    D -.->|"tried: more data instead of a teacher"| F
    F -.->|"no gain, dropped"| G
    G -->|"tune to VN"| H
    H -->|"earlier, but too many false alarms"| I

    classDef rule fill:#f3f4f6,stroke:#9ca3af,color:#111
    classDef kept fill:#dbeafe,stroke:#2563eb,color:#111
    classDef phone fill:#dcfce7,stroke:#16a34a,color:#111
    classDef dropped fill:#fee2e2,stroke:#dc2626,color:#111
    classDef next fill:#fef3c7,stroke:#d97706,color:#111
    class A rule
    class B,C,D,G,H kept
    class E phone
    class F dropped
    class I next
```

**Colours:** grey = rule, blue = trained and kept, green = on the phone now, red = tried and dropped, amber = training now.

| Step | What the model learns from | Which moment | Signal on calm driving | Result |
|---|---|---|---|---|
| 1 · TTC rule | box growth (no learning) | last 0.6 s | — | AP 0.593 |
| 2 · Model zoo | crash label | clip | none | AP 0.882 (two-frame) |
| 3 · student_vits | crash label | 2 s window | none | AP 0.857 |
| 4 · student_vits_kd | + BADAS probability, 1 number | same window | ≈ 0 every time | AP 0.891 |
| 5 · kd_vn (phone) | + VN labels | same window | ≈ 0 | VN: 21% FA, 0.63 s lead |
| 6 · SSL | masked pixels | same window | full, but present only | dropped |
| 7 · h3n | 3 s danger labels | up to 3 s ahead | none | 2.37 s lead, 31% FA |
| 8 · vn_h3n | h3n + VN | up to 3 s ahead | none | VN: 2.13 s lead, 45% FA |
| 9 · jepa | BADAS scene summary, 768 numbers | **1 s and 2 s in the future** | **full** | training |
