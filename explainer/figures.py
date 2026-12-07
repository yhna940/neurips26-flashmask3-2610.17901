"""Explainer figures for FlashMask-3, rendered with explainer/render_media.sh.

Three scenes, each checked against the kernel source at PaddlePaddle/flash-attention
1f3e4bb (third_party/flash-attention/csrc/flashmask_v2):

- ColumnMask: the column-wise sparse mask. Column j (a key) stores the query rows it hides,
  [LTS_j, LTE_j) below the diagonal and [UTS_j, UTE_j) above it (flash_mask.hpp,
  apply_flashmask_bwd: `row_idx >= s_lt_start[col] && row_idx < s_lt_end[col]`).
- BlockSkip: tile classification. A precompute kernel (scanMaxMinChunkedKernel) stores the
  min and max of each bound per key block; `generate_n_block` then marks a tile fully
  masked when `m_block_s >= lt_start_max && m_block_e <= lt_end_min`, partially masked when
  `m_block_s < lt_end_max && m_block_e > lt_start_min`, and writes the kept tiles as
  `n_block` (partial) or `-n_block - 1` (no mask needed) into a shared-memory list.
- WarpPipeline: the three warp roles (flash_fwd_kernel_sm90.h): warp group 0, warps 1-3
  (96 threads) run generate_n_block, warp 0 issues TMA loads only for listed tiles, warp
  groups 1 and 2 run WGMMA and apply the row mask only on partial tiles.

Every number on screen is computed here from the small example masks.
"""

from __future__ import annotations

import numpy as np
from manim import (DOWN, LEFT, ORIGIN, RIGHT, UP, Arrow, Create, FadeIn, FadeOut,
                   FadeTransform, Indicate, LaggedStartMap, Line, Rectangle, RoundedRectangle,
                   Scene, Square, SurroundingRectangle, VGroup, Write)

from mstyle import (ATTEND, BG, FM3, GRAY, LABEL, MASKED, PANEL, PARTIAL, SKIP, UNMASKED, WHITE,
                    txt)


# ---------------------------------------------------------------- example masks


def causal_document(doc_lens: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """(dense allow mask [S, S], LTS [S]) for a causal document mask."""
    S = sum(doc_lens)
    ends = np.repeat(np.cumsum(doc_lens), doc_lens)
    i = np.arange(S).reshape(-1, 1)
    j = np.arange(S).reshape(1, -1)
    allow = (j <= i) & ~(i >= ends[None, :])
    return allow, ends


def document(doc_lens: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(dense allow mask, LTS, UTE) for a bidirectional document mask."""
    S = sum(doc_lens)
    ends = np.repeat(np.cumsum(doc_lens), doc_lens)
    starts = np.repeat(np.cumsum(doc_lens) - doc_lens, doc_lens)
    i = np.arange(S).reshape(-1, 1)
    allow = ~((i >= ends[None, :]) | (i < starts[None, :]))
    return allow, ends, starts


def grid(allow: np.ndarray, cell: float, colors=(ATTEND, MASKED)) -> VGroup:
    S = allow.shape[0]
    g = VGroup()
    for i in range(S):
        for j in range(S):
            sq = Square(side_length=cell * 0.92, stroke_width=0,
                        fill_color=colors[0] if allow[i, j] else colors[1], fill_opacity=1)
            sq.move_to(np.array([(j - (S - 1) / 2) * cell, ((S - 1) / 2 - i) * cell, 0]))
            g.add(sq)
    return g


def vector_row(values, cell: float, color=LABEL, size=14) -> VGroup:
    n = len(values)
    return VGroup(*[txt(str(int(v)), size, color).move_to(np.array([(j - (n - 1) / 2) * cell, 0, 0]))
                    for j, v in enumerate(values)])


# ---------------------------------------------------------------- scenes


class ColumnMask(Scene):
    """A dense S x S mask becomes four length-S vectors, one bound pair per key column."""

    def construct(self):
        self.camera.background_color = BG
        docs = [5, 4, 3]
        S, cell = sum(docs), 0.38
        allow, lts = causal_document(docs)

        title = txt("A mask, read one key column at a time", 30, WHITE).to_edge(UP, buff=0.4)
        g = grid(allow, cell).shift(LEFT * 3.4 + UP * 0.2)
        q_lab = txt("queries", 18, GRAY).rotate(np.pi / 2).next_to(g, LEFT, buff=0.25)
        k_lab = txt("keys", 18, GRAY).next_to(g, UP, buff=0.15)
        self.play(Write(title), run_time=0.8)
        self.play(LaggedStartMap(FadeIn, g, lag_ratio=0.004), FadeIn(q_lab), FadeIn(k_lab), run_time=1.5)
        dense = txt(f"causal document mask, documents {docs}: {S} x {S} = {S * S} entries", 20, LABEL)
        dense.to_edge(DOWN, buff=0.5)
        self.play(FadeIn(dense), run_time=0.6)
        self.wait(0.6)

        # One column: key 1 is hidden from every query row at or below its document's end.
        j = 1
        col = VGroup(*[g[i * S + j] for i in range(S)])
        box = SurroundingRectangle(col, color=PARTIAL, buff=0.03, stroke_width=3)
        first = int(lts[j])
        note = txt(f"key {j}: rows {first}..{S - 1} are masked, so LTS = {first}", 20, PARTIAL)
        note.next_to(g, RIGHT, buff=0.45).shift(UP * 1.6)
        self.play(Create(box), FadeIn(note), run_time=0.8)
        self.play(Indicate(VGroup(*[g[i * S + j] for i in range(first, S)]), color=PARTIAL), run_time=0.9)
        self.wait(0.5)

        row = vector_row(lts, cell).next_to(g, DOWN, buff=0.25)
        row_lab = txt("LTS", 18, PARTIAL).next_to(row, LEFT, buff=0.25)
        self.play(FadeOut(box), FadeIn(row_lab), LaggedStartMap(FadeIn, row, lag_ratio=0.08), run_time=1.2)
        count = txt(f"{S * S} mask entries  ->  {S} numbers", 22, WHITE).next_to(note, DOWN, buff=0.5)
        self.play(FadeTransform(dense, count.copy().set_opacity(0)), FadeIn(count), run_time=0.8)
        self.wait(0.8)

        # Bidirectional documents need the upper triangle too: UTE hides rows above.
        allow2, lts2, ute2 = document(docs)
        g2 = grid(allow2, cell).move_to(g)
        row2 = vector_row(lts2, cell).move_to(row)
        ute_row = vector_row(ute2, cell, color=UNMASKED).next_to(row2, DOWN, buff=0.12)
        ute_lab = txt("UTE", 18, UNMASKED).next_to(ute_row, LEFT, buff=0.25)
        note2 = txt("bidirectional: UTE hides the rows above", 20, UNMASKED).move_to(note).align_to(note, LEFT)
        self.play(FadeTransform(g, g2), FadeTransform(row, row2), FadeTransform(note, note2), run_time=1.0)
        self.play(FadeIn(ute_lab), LaggedStartMap(FadeIn, ute_row, lag_ratio=0.08), run_time=1.0)
        self.wait(0.6)

        rule = VGroup(
            txt("each key j stores two row intervals:", 20, LABEL),
            txt("[LTS_j, LTE_j)  masked below the diagonal", 20, PARTIAL),
            txt("[UTS_j, UTE_j)  masked above the diagonal", 20, UNMASKED),
            txt("four vectors of length S:", 20, WHITE),
            txt("O(S) memory instead of O(S^2)", 20, WHITE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.22).next_to(note2, DOWN, buff=0.4).align_to(note2, LEFT)
        self.play(FadeOut(count), run_time=0.4)
        self.play(LaggedStartMap(FadeIn, rule, lag_ratio=0.3), run_time=1.4)
        self.wait(2)


class BlockSkip(Scene):
    """Per-tile min/max of the bounds sorts tiles into skipped, partial, and unmasked."""

    def construct(self):
        self.camera.background_color = BG
        docs, T = [6, 6, 4], 4
        S, cell = sum(docs), 0.3
        allow, lts = causal_document(docs)
        nb = S // T

        title = txt("Which tiles does the kernel need?", 30, WHITE).to_edge(UP, buff=0.4)
        g = grid(allow, cell).shift(LEFT * 3.0 + DOWN * 0.1)
        self.play(Write(title), LaggedStartMap(FadeIn, g, lag_ratio=0.003), run_time=1.4)
        lines = VGroup()
        for t in range(1, nb):
            off = (t * T - S / 2) * cell
            lines.add(Line(g.get_top() + np.array([off, 0, 0]), g.get_bottom() + np.array([off, 0, 0]), color=GRAY, stroke_width=1.5))
            lines.add(Line(g.get_left() + np.array([0, -off, 0]), g.get_right() + np.array([0, -off, 0]), color=GRAY, stroke_width=1.5))
        sub = txt(f"S = {S}, tiles of {T} x {T}, causal documents {docs}", 20, GRAY).next_to(g, DOWN, buff=0.3)
        self.play(Create(lines), FadeIn(sub), run_time=0.8)

        # Per key block: min and max of LTS (scanMaxMinChunkedKernel).
        mn = [int(lts[b * T:(b + 1) * T].min()) for b in range(nb)]
        mx = [int(lts[b * T:(b + 1) * T].max()) for b in range(nb)]
        mm = VGroup(*[txt(f"{mn[b]}..{mx[b]}", 16, PARTIAL).move_to(
            np.array([g.get_left()[0] + (b * T + T / 2) * cell, g.get_top()[1] + 0.25, 0])) for b in range(nb)])
        mm_lab = txt("min..max of LTS per key tile", 18, PARTIAL).next_to(mm, UP, buff=0.12)
        self.play(FadeIn(mm_lab), LaggedStartMap(FadeIn, mm, lag_ratio=0.2), run_time=1.0)

        rules = VGroup(
            txt("query tile rows [r, r+4):", 18, LABEL),
            txt("r >= max LTS  ->  skip (never loaded)", 18, GRAY),
            txt("r + 4 > min LTS  ->  partial (apply mask)", 18, PARTIAL),
            txt("otherwise  ->  unmasked (no mask work)", 18, UNMASKED),
            txt("above the diagonal: causal, never visited;", 14, GRAY),
            txt("diagonal tiles also get the usual causal mask", 14, GRAY),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.16).next_to(g, RIGHT, buff=0.7).align_to(g, UP)
        self.play(LaggedStartMap(FadeIn, rules, lag_ratio=0.25), run_time=1.4)

        # Classify every tile with generate_n_block's rule (1-bound causal case).
        tiles, kinds = VGroup(), {}
        for i in range(nb):
            for j in range(i + 1):
                r0, r1 = i * T, i * T + T
                if r0 >= mx[j]:
                    kind, color = "skip", SKIP
                elif r1 > mn[j]:
                    kind, color = "partial", PARTIAL
                else:
                    kind, color = "unmasked", UNMASKED
                kinds[(i, j)] = kind
                rect = Rectangle(width=T * cell * 0.94, height=T * cell * 0.94, stroke_width=0, fill_color=color, fill_opacity=0.92)
                rect.move_to(np.array([g.get_left()[0] + (j * T + T / 2) * cell, g.get_top()[1] - (i * T + T / 2) * cell, 0]))
                rect.add(txt({"skip": "skip", "partial": "partial", "unmasked": "unmasked"}[kind], 12,
                             GRAY if kind == "skip" else BG).move_to(rect))
                tiles.add(rect)
        self.play(g.animate.set_opacity(0.35), LaggedStartMap(FadeIn, tiles, lag_ratio=0.15), run_time=1.6)
        n_skip = sum(k == "skip" for k in kinds.values())
        n_part = sum(k == "partial" for k in kinds.values())
        n_un = sum(k == "unmasked" for k in kinds.values())
        tally = txt(f"{len(kinds)} tiles: {n_skip} skipped, {n_part} partial, {n_un} unmasked", 18, WHITE)
        tally.next_to(rules, DOWN, buff=0.45).align_to(rules, LEFT)
        self.play(FadeIn(tally), run_time=0.6)
        self.wait(0.6)

        # The list one query tile gets: kept tiles, right to left, encoded n or -n-1.
        i = 2
        kept = [j for j in range(i, -1, -1) if kinds[(i, j)] != "skip"]
        enc = [j if kinds[(i, j)] == "partial" else -j - 1 for j in kept]
        row_box = SurroundingRectangle(VGroup(*[tiles[k] for k in range(len(tiles)) if k in
                                                [sum(range(1, i + 1)) + j for j in range(i + 1)]]),
                                       color=WHITE, buff=0.02, stroke_width=2.5)
        lst = txt(f"query tile {i} gets the list {enc}", 18, WHITE).next_to(tally, DOWN, buff=0.35).align_to(rules, LEFT)
        expl = txt("n: partial,  -n-1: unmasked", 16, GRAY).next_to(lst, DOWN, buff=0.15).align_to(rules, LEFT)
        self.play(Create(row_box), FadeIn(lst), FadeIn(expl), run_time=1.0)
        self.wait(2)


class WarpPipeline(Scene):
    """Three warp roles: index generator, TMA loader, and two WGMMA consumer warp groups."""

    def construct(self):
        self.camera.background_color = BG
        title = txt("One CTA, three roles", 30, WHITE).to_edge(UP, buff=0.4)
        self.play(Write(title), run_time=0.7)

        def box(label, sub, color, w=2.7, h=1.3):
            r = RoundedRectangle(corner_radius=0.12, width=w, height=h, stroke_color=color, stroke_width=2.5,
                                 fill_color=PANEL, fill_opacity=1)
            t = VGroup(*[txt(x, 18, color) for x in label.split("\n")],
                       *[txt(x, 13, GRAY) for x in sub.split("\n")]).arrange(DOWN, buff=0.06).move_to(r)
            return VGroup(r, t)

        gen = box("KV Index\nGenerator", "warp group 0\nwarps 1-3, 96 threads", PARTIAL)
        load = box("KV Loader", "warp group 0\nwarp 0, TMA", UNMASKED)
        mma1 = box("MMA Consumer", "warp group 1\n128 threads", FM3, h=1.1)
        mma2 = box("MMA Consumer", "warp group 2\n128 threads", FM3, h=1.1)
        cons = VGroup(mma1, mma2).arrange(DOWN, buff=0.35)

        # The list query tile 2 got in BlockSkip, read right to left by the kernel.
        queue_items = [-3, 1]
        q = VGroup(*[RoundedRectangle(corner_radius=0.06, width=0.7, height=0.5, stroke_width=0,
                                      fill_color=PARTIAL if v >= 0 else UNMASKED, fill_opacity=0.9)
                     for v in queue_items]).arrange(DOWN, buff=0.1)
        for r, v in zip(q, queue_items):
            r.add(txt(str(v), 18, BG).move_to(r))
        row = VGroup(gen, q, load, cons).arrange(RIGHT, buff=0.9).move_to(DOWN * 0.1)
        q_lab = txt("tile list\n(shared mem)", 13, GRAY).next_to(q, UP, buff=0.12)
        arrows = VGroup(Arrow(gen.get_right(), q.get_left(), buff=0.1, color=PARTIAL, stroke_width=3),
                        Arrow(q.get_right(), load.get_left(), buff=0.1, color=UNMASKED, stroke_width=3),
                        Arrow(load.get_right(), mma1.get_left(), buff=0.1, color=FM3, stroke_width=3),
                        Arrow(load.get_right(), mma2.get_left(), buff=0.1, color=FM3, stroke_width=3))
        self.play(LaggedStartMap(FadeIn, VGroup(gen, load, mma1, mma2), lag_ratio=0.2), run_time=1.2)

        notes = VGroup(
            txt("1. reads min/max of LTS, LTE, UTS, UTE per key tile and writes only the tiles to compute", 16, PARTIAL),
            txt("2. issues TMA loads of K and V for listed tiles only", 16, UNMASKED),
            txt("3. QK^T, row mask only when the id is >= 0 (partial), softmax, PV", 16, FM3),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).to_edge(DOWN, buff=0.9)
        self.play(Create(arrows[0]), LaggedStartMap(FadeIn, q, lag_ratio=0.3), FadeIn(q_lab), FadeIn(notes[0]), run_time=1.0)
        self.wait(0.5)
        self.play(Create(arrows[1]), FadeIn(notes[1]), run_time=0.8)
        self.wait(0.4)
        self.play(Create(arrows[2]), Create(arrows[3]), FadeIn(notes[2]), run_time=0.8)
        self.play(Indicate(q[1], color=PARTIAL), run_time=0.6)
        foot = txt("In FA3 these 96 producer threads idle: one thread issues the TMA loads.", 16, LABEL)
        foot.next_to(notes, DOWN, buff=0.25)
        self.play(FadeIn(foot), run_time=0.6)
        self.wait(2)
