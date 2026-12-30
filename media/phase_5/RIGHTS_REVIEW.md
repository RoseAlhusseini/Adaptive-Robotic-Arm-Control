# Rights review: Phase 5 local replay media

Status: **Rights review complete — no third-party barrier found. The owner explicitly approved public distribution of these ten MP4 files and three stills on 2026-12-30, subject to this review and the bundled third-party notices.**

Scope: the ten MP4 files and three stills in this folder (identities in [VIDEO_SHA256SUMS](VIDEO_SHA256SUMS) and [PROVENANCE_P5.csv](PROVENANCE_P5.csv)).

| Input | Finding |
|---|---|
| Robot meshes | The Phase 5 model bundle used for rendering contains 28 mesh files; all 28 match, byte for byte (SHA-256), the audited set in [ASSET_LICENSE_MAP.csv](../ASSET_LICENSE_MAP.csv) (MuJoCo Menagerie revision 0b8773ab; UR5e BSD-3-Clause, Robotiq 2F-85 BSD-2-Clause). No other mesh or image file is present. |
| Scene XMLs | The three task scenes (push, pick_and_place, switch) are byte-identical to the scenes of the cleared Phase 1–4 media (SHA-256 prefixes b6dcc2ec, 2de1a4e5, c7bff6db); no external texture is referenced. |
| Renderer | MuJoCo 3.8.1 offscreen renderer (Apache-2.0); rendered output carries no license condition. |
| Overlay text | DejaVu Sans, as in the cleared media; the existing [font notice](../licenses/LICENSE_DEJAVU.txt) applies. |
| Controllers and data | The owner's own frozen Phase 5 implementation, policies, calibration and diagnoser; no third-party data, person, trademark used as endorsement, or audio. |

Conditions for distribution: keep the bundled [third-party notices](../THIRD_PARTY_NOTICES.md) and license texts, keep the on-screen label "Local replay using the final implementation. Not original production footage.", and present the clips as illustrative single episodes, not as performance evidence or original production footage.

Earlier media clearance ([RIGHTS_CLEARANCE.md](../RIGHTS_CLEARANCE.md)) covers only the 15 Phase 1–4 recordings and is not extended by this review. The three October 2026 historical V5 demonstrations are not part of this folder.
