# Media rights clearance

Status: **All 15 MP4 files cleared for the proposed media-only distribution with the bundled third-party notices. No upload is authorized by this report.**

Each of the 28 rendered mesh files exactly matches official upstream Git blob bytes at Menagerie revision 0b8773ab17a2472e819ac366cd9f73d4df352435. The UR5e model is BSD-3-Clause and the Robotiq 2F-85 model is BSD-2-Clause. Both permit use and redistribution with the supplied notices/conditions; the package retains complete license text and the BSD-3 non-endorsement condition. Asset identities and pinned source links are in ASSET_LICENSE_MAP.csv; complete notices are in THIRD_PARTY_NOTICES.md.

All three scene XMLs reference only those meshes; no external texture/image file is referenced. The remaining scene objects are owner-approved task geometry and procedural graphics. The MP4s contain no audio stream. Caption text uses DejaVu Sans; the packaged font notice is retained. No model, mesh, XML, font binary or encoder executable is added to the public media package.

This finding covers this exact MP4 manifest and these observed inputs. It is not a blanket release authorization for the private research workspace, other assets or future modified footage. No third-party name is used as an endorsement. The owner retains the decision to publish; no new permissive license for the original media is invented.

Licenses: [UR5e](licenses/universal_robots_ur5e_LICENSE.txt), [Robotiq](licenses/robotiq_2f85_LICENSE.txt), [caption font](licenses/LICENSE_DEJAVU.txt).

The three additional seed-5,000,001 Switch replays use the same unchanged audited Switch scene, 28 mesh inputs and caption font as the original set. No new external rendering asset or audio source was introduced. Their exact SHA-256 identities are in VIDEO_SHA256SUMS and ADDITIONAL_SWITCH_PROVENANCE.csv. Existing third-party notices and full license texts are retained unchanged.

## Phase 5 local replays addendum

On 2026-12-30 the owner explicitly approved public distribution of the ten Phase 5 local replay MP4 files and three stills in [phase_5/](phase_5/README.md) (seven individual replays and three synchronized V4-versus-V5 comparisons), subject to the completed [rights review](phase_5/RIGHTS_REVIEW.md) and the bundled third-party notices. They use the same 28 audited mesh files, the same three scene XMLs and the same DejaVu Sans caption font as the recordings above. Exact identities: [phase_5/VIDEO_SHA256SUMS](phase_5/VIDEO_SHA256SUMS). Every clip keeps the label "Local replay using the final implementation. Not original production footage." This addendum covers only these exact files; the October 2026 historical V5 demonstrations and any other footage remain excluded.
