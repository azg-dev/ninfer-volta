# 2026-12-27: Taobao SXM2-to-PCIe carrier boards for a V100

Archived discussion from r/v100. Short link as sent: <https://www.reddit.com/r/v100/s/hFy2N8pPCv>. Title: "Differences between these 3 Taobao SXM2-to-PCIe carrier boards for Tesla V100? Which to buy/avoid?". Author `u/lekhoi_trym_to`, posted about 12 hours before this capture, 1 upvote, 6 comments. Reddit refused a direct fetch from this host, so the post and comment tree were read through a Redlib mirror; the short link resolved there to the same thread. The thread is young, so later comments are not in this capture.

## The post

The author wants one SXM2-to-PCIe x16 adapter for a single V100 in a desktop or workstation chassis with an active fan shroud, and compares three Taobao variants at ¥175 to ¥279 (about $25 to $40):

| Variant | Price | What the author describes |
| --- | --- | --- |
| Green PCB, "SXM2 TO PCIE_X16" | ¥279 | Temperature-controlled fan headers ("带温控感应"), 3x 4-pin PWM headers, dual 8-pin PCIe power, visible trace routing between the SXM2 connector and the x16 edge |
| Black PCB, unlabeled | ¥240 | Same layout and component placement as the ¥279 green board (3x 4-pin headers, dual 8-pin, same IC and capacitor layout at the power input), black solder mask |
| Green PCB, "SMX2-PCIe V1.1" | ¥175 | Simpler layout: silkscreen typo ("SMX2"), 1x 4-pin fan header, fewer inductors and capacitors on the power input stage, dual 8-pin power |

His three questions: whether the ¥279 and ¥240 boards are the same design in different mask colours or a real revision; whether the cheap V1.1 board is missing anything that matters (12 V filtering, SMBus or temperature sensing, Gen3 x16 signal integrity) for a single card; and whether any of the three has known failure points such as SXM2 connector tolerance, 8-pin pinout problems or broken PWM control.

## The comments

Six replies, all kept: none are jokes, and none answers with measurements.

- `u/Trademarkd` (Contributor, score 2): discussing type and model is fine, but avoid recommending any particular store or seller, for several reasons. This is a subreddit rule statement, not board advice. No seller links are recorded in this archive for that reason.
- `u/jjusko20` (flair SXM2): vouches for the black PCB, with no detail.
- `u/Sudden-Guide` (flair SXM2): "No difference."
- `u/Greedy_Reality_2539`: the boards share a design built to different price points, and the black one has supposedly beefier power delivery components than the first green one. Functionally he sees no difference, because inference does not rely heavily on PCIe bus speed. If failure is a worry, cap power to 200 to 220 W.
- `u/Electrical-Monk-2520`: runs a board identical to the black one but on a green PCB, with no issues.
- `u/Particular-Award118`: notes the fan headers, and that the black board has ARGB.

## What this means for the two-card plan

The one substantive claim, that inference is not PCIe-bandwidth-bound, is about a single card's host link. It does not transfer to a TP2 pair without an NVLink bridge: the per-layer residual all-reduce then crosses the host PCIe path between the two carrier boards. The [Dec 27 collective ledger](../README.md#2026-12-27-per-rank-collective-shapes-bytes-and-lifetimes) puts one 2048-column prefill chunk at roughly 328 MiB of payload per rank against about 164 KiB per decode step, so board and link quality matter for prefill and barely at all for decode. The power-cap suggestion is separately useful for a desktop chassis with fan shrouds, since a 300 W card on a passively cooled SXM2 carrier depends on those headers.

Nothing here is measurement evidence. The replies are single-card anecdotes, the thread has no thermal, throughput or reliability data, and no reply addresses the SXM2 connector tolerance or 8-pin pinout questions. Board revisions cannot be confirmed from photographs, and no seller or listing is endorsed. Treat this as a lead for what to inspect before buying, not as qualification.
