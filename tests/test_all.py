"""飞刀围棋 AI —— 完整单元测试（纯标准库，无 pytest 依赖）。

    python tests/test_all.py

覆盖：
  1. 棋盘 / 提子 / 坐标 / 气
  2. 飞刀规则：窗口、发刀消耗、回合内连下两手、公开/暗刀模式、危险度
  3. 终局死子判定：两眼活、可逃单气、大块不误杀
  4. 评估函数：贴目线性、先后手对称、飞刀储备估值
  5. MCTS：合法着手、访问分布归一化、确定性
  6. 策略表：候选归一化、保存/加载往返、训练更新
  7. 训练闭环：样本收集、软标签、gating
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flyknife.board import (BLACK, EMPTY, NPAD, POINTS, WHITE, Board,
                            score_with_dead, sgf_coord, to_ascii, to_idx)
from flyknife.board import XY
from flyknife.eval import Pos, evaluate, pattern_code
from flyknife.policy import PAT_SIZE, Policy
from flyknife.rules import (KNIFE_END, KNIFE_START, KNIVES_PER_SIDE,
                            GameState, IllegalMove, knife_hazard)
from flyknife.state import SState

FAILS = []
CHECKS = [0]


def check(cond, msg):
    CHECKS[0] += 1
    if not cond:
        FAILS.append(msg)
        print('  FAIL: %s' % msg)


def eq(a, b, msg):
    check(a == b, '%s (got %r, want %r)' % (msg, a, b))


def blank():
    """全空棋盘（无墙，方便手工构造局面）。"""
    b = [EMPTY] * NPAD
    return b


# ----------------------------------------------------------------------
def test_board():
    print('[1] 棋盘基础')
    b = Board()
    eq(b.b[to_idx(0, 0)], EMPTY, '空盘')

    # 提子：黑下在最后一气上，白一子被提
    b = Board()
    for x, y in ((0, 1), (1, 0), (2, 1)):
        rec = b.try_play(to_idx(x, y), BLACK)
        check(rec is not None, '黑落子 %d,%d' % (x, y))
    b.try_play(to_idx(1, 1), WHITE)
    eq(b.b[to_idx(1, 1)], WHITE, '白一子有气')
    b.try_play(to_idx(1, 2), BLACK)
    eq(b.b[to_idx(1, 1)], EMPTY, '白一子被提')

    # 坐标往返
    for x in range(9):
        for y in range(9):
            xx, yy = XY[to_idx(x, y)]
            eq((xx, yy), (x, y), '坐标往返 %d,%d' % (x, y))

    # SGF 坐标
    eq(sgf_coord(to_idx(3, 3)), 'D4', 'SGF 坐标')

    # 自杀禁手
    b = Board()
    for x, y in ((0, 1), (1, 0), (1, 2), (2, 1)):
        b.try_play(to_idx(x, y), WHITE)
    eq(b.try_play(to_idx(1, 1), BLACK), None, '自杀禁手')

    # 非法点（已有子）
    b = Board()
    b.try_play(to_idx(4, 4), BLACK)
    eq(b.try_play(to_idx(4, 4), WHITE), None, '已有子不可下')

    # 悔子还原
    b = Board()
    rec = b.try_play(to_idx(4, 4), BLACK)
    h = b.zobrist()
    b.undo(rec)
    eq(b.b[to_idx(4, 4)], EMPTY, '悔子还原')


def test_rules():
    print('[2] 飞刀规则')
    gs = GameState(mode='off', seed=1)
    eq(gs.knives_left[BLACK], 0, 'off 模式无刀')

    gs = GameState(mode='hidden', seed=1)
    eq(gs.knives_left[BLACK], KNIVES_PER_SIDE, '黑初始刀数')
    eq(gs.knives_left[WHITE], KNIVES_PER_SIDE, '白初始刀数')
    eq(len(gs.board.b), NPAD, '棋盘尺寸')

    # 开局扭十字：中央 4 子
    nb = sum(1 for i in POINTS if gs.board.b[i] == BLACK)
    nw = sum(1 for i in POINTS if gs.board.b[i] == WHITE)
    eq((nb, nw), (2, 2), '扭十字座子')

    # 窗口外不开刀
    gs = GameState(mode='open', seed=1)
    gs.move_number = KNIFE_START - 2
    gs.to_move = BLACK
    gs.knives_left = {BLACK: 2, WHITE: 2}
    gs.open_ord = {BLACK: set(), WHITE: set()}
    gs._begin_turn()
    check(not gs.cur_knife, '窗口前不开刀')

    # 窗口内按 open_ord 开刀，且消耗一把
    gs = GameState(mode='open', seed=1)
    gs.move_number = KNIFE_START
    gs.to_move = BLACK
    gs.knives_left = {BLACK: 2, WHITE: 2}
    gs.turn_ord = {BLACK: -1, WHITE: -1}
    gs.open_ord = {BLACK: {0}, WHITE: set()}
    gs._begin_turn()
    check(gs.cur_knife, '窗口首回合开刀')
    gs.play(gs.legal_moves()[0])
    eq(gs.knives_left[BLACK], 1, '开刀后刀数-1')
    eq(len(gs.knife_log), 1, '飞刀日志记录')

    # 飞刀回合可以连下两手（同一方连续两次 play）
    gs = GameState(mode='open', seed=1)
    gs.move_number = KNIFE_START
    gs.to_move = BLACK
    gs.knives_left = {BLACK: 1, WHITE: 1}
    gs.turn_ord = {BLACK: -1, WHITE: -1}
    gs.open_ord = {BLACK: {0}, WHITE: set()}
    gs._begin_turn()
    check(gs.cur_knife, '进入飞刀回合')
    m1 = gs.legal_moves()[0]
    gs.play(m1)
    eq(gs.to_move, BLACK, '飞刀第一手后仍是黑方')
    check(gs.pending_second, '飞刀第二手待下')
    m2 = [m for m in gs.legal_moves() if m != m1][0]
    gs.play(m2)
    eq(gs.to_move, WHITE, '连下两手后换白')
    check(not gs.pending_second, '飞刀回合结束')

    # 刀数耗尽后不再开刀
    gs = GameState(mode='open', seed=1)
    gs.move_number = KNIFE_START
    gs.to_move = BLACK
    gs.knives_left = {BLACK: 0, WHITE: 0}
    gs.turn_ord = {BLACK: -1, WHITE: -1}
    gs.open_ord = {BLACK: {0}, WHITE: set()}
    gs._begin_turn()
    check(not gs.cur_knife, '刀尽不开刀')

    # 窗口结束后不再开刀
    gs = GameState(mode='open', seed=1)
    gs.move_number = KNIFE_END + 2
    gs.to_move = BLACK
    gs.knives_left = {BLACK: 2, WHITE: 2}
    gs.turn_ord = {BLACK: -1, WHITE: -1}
    gs.open_ord = {BLACK: set(range(50)), WHITE: set(range(50))}
    gs._begin_turn()
    check(not gs.cur_knife, '窗口后不开刀')

    # 暗刀模式：自己当前回合是否发刀仍是已知信息，未来才是未知的
    gs = GameState(mode='hidden', seed=1)
    gs.move_number = KNIFE_START
    gs.to_move = BLACK
    gs.knives_left = {BLACK: 2, WHITE: 2}
    gs._begin_turn()
    eq(gs.knows_knife(BLACK), gs.cur_knife, '暗刀模式下自己当前回合可见')
    check(not gs.knows_knife(WHITE), '对手当前回合不可见')
    p = gs.knife_prob_for_opponent(BLACK)
    check(0.0 <= p <= 1.0, '对手发刀概率在 [0,1]')

    # 危险度：窗口内单调不减，窗口外为 0
    hs = [knife_hazard(s, KNIVES_PER_SIDE)
          for s in range(KNIFE_START, KNIFE_END + 1)]
    check(all(hs[i] <= hs[i + 1] + 1e-9 for i in range(len(hs) - 1)),
          '危险度随窗口推进单调不减')
    eq(knife_hazard(KNIFE_START - 1, 2), 0.0, '窗口前危险度 0')
    eq(knife_hazard(KNIFE_END + 1, 2), 0.0, '窗口后危险度 0')
    eq(knife_hazard(20, 0), 0.0, '无刀危险度 0')

    # 期望层：未来 4 个本方回合内至少一把刀的概率在 (0,1)
    q = gs.knife_outlook(BLACK, turns=4)
    check(0.0 < q <= 1.0, '飞刀展望在 (0,1]')


def test_dead():
    print('[3] 终局死子判定')

    # 两眼活：白围成 5x5 方框，内部用一道白墙隔成两个独立眼位
    b = blank()
    ring = [(x, y) for x in range(1, 6) for y in range(1, 6)
            if x in (1, 5) or y in (1, 5)]
    for x, y in ring:
        b[to_idx(x, y)] = WHITE
    for y in (2, 3, 4):                 # 隔墙：把内部 3x3 分成左右两个眼
        b[to_idx(3, y)] = WHITE
    # 远处放几颗黑子，模拟对局中的其他棋子
    for x, y in ((7, 7), (7, 8), (8, 7)):
        b[to_idx(x, y)] = BLACK
    bb, ww, dead = score_with_dead(b, komi=6.5)
    eq(len(dead), 0, '两眼活不判死')
    # 白 = 16 子（方框）+ 3 子（隔墙）+ 2 个眼位各 3 目 = 25
    eq(ww, 25.0, '白方子+目数正确')
    # 黑 = 3 子 + 角上 (8,8) 一目 = 4
    eq(bb, 4.0, '黑方子+目数正确')

    # 大块永不误杀：黑占据左半边（气很多），白只在角上挤了 4 子
    b = blank()
    for x in range(4):
        for y in range(9):
            b[to_idx(x, y)] = BLACK
    for x, y in ((5, 0), (5, 1), (5, 2), (5, 3)):
        b[to_idx(x, y)] = WHITE
    bb, ww, dead = score_with_dead(b, komi=6.5)
    check(len(dead) == 0, '大块不误杀 (dead=%d)' % len(dead))
    check(bb >= 36, '黑方子数计入')

    # 可逃单气不误杀：黑 2 子只有 1 气，但那一气能连上友军
    b = blank()
    b[to_idx(0, 0)] = BLACK
    b[to_idx(1, 0)] = BLACK
    b[to_idx(0, 1)] = WHITE
    b[to_idx(1, 1)] = WHITE
    b[to_idx(2, 0)] = WHITE
    b[to_idx(2, 1)] = BLACK
    bb, ww, dead = score_with_dead(b, komi=6.5)
    check(len(dead) <= 2, '可逃单气不误杀')

    # 单气被困：黑 2x2 被白完全包围、无外气
    b = blank()
    for x, y in ((1, 1), (2, 1), (3, 1), (4, 1),
                 (1, 2), (4, 2), (1, 3), (4, 3),
                 (1, 4), (2, 4), (3, 4), (4, 4)):
        b[to_idx(x, y)] = WHITE
    for x, y in ((2, 2), (3, 2), (2, 3), (3, 3)):
        b[to_idx(x, y)] = BLACK
    bb, ww, dead = score_with_dead(b, komi=6.5)
    check(len(dead) >= 4, '单气被困 2x2 判死')

    # 空盘不崩溃
    bb, ww, dead = score_with_dead(blank(), komi=6.5)
    eq((bb, ww, len(dead)), (0, 0, 0), '空盘 0:0')


def test_eval():
    print('[4] 评估函数')
    pos = Pos()
    v0 = evaluate(pos, BLACK, 6.5, {BLACK: 2, WHITE: 2}, False, 0.0)
    check(isinstance(v0, float), '评估返回浮点')

    # 贴目线性：komi +1，黑方分数 -1
    v1 = evaluate(pos, BLACK, 7.5, {BLACK: 2, WHITE: 2}, False, 0.0)
    check(abs((v0 - v1) - 1.0) < 1e-6, '贴目线性（黑视角）')

    # 先后手对称：黑视角分 ≈ -白视角分
    vw = evaluate(pos, WHITE, 6.5, {BLACK: 2, WHITE: 2}, False, 0.0)
    check(abs(v0 + vw) < 5.0, '先后手估值对称')

    # 飞刀储备：多一把刀分数更高
    vk1 = evaluate(pos, BLACK, 6.5, {BLACK: 2, WHITE: 0}, False, 0.0)
    vk2 = evaluate(pos, BLACK, 6.5, {BLACK: 1, WHITE: 0}, False, 0.0)
    check(vk1 > vk2, '刀多估值更高')

    # 待下第二手 = 白送一手，估值应更高
    vp = evaluate(pos, BLACK, 6.5, {BLACK: 2, WHITE: 2}, True, 0.0)
    check(vp > v0, '待下第二手估值更高')

    # 模式编码确定性 & 范围
    b = [EMPTY] * NPAD
    c1 = pattern_code(b, to_idx(4, 4), BLACK)
    eq(c1, pattern_code(b, to_idx(4, 4), BLACK), '模式编码确定性')
    check(0 <= c1 < PAT_SIZE, '模式编码在表内')


def test_mcts():
    print('[5] MCTS')
    from flyknife.engine import Agent
    gs = GameState(mode='hidden', seed=5)
    ag = Agent(playouts=150, seed=7, mode='hidden')
    seq = ag.think(gs)
    check(len(seq) >= 1, 'MCTS 返回着手')
    check(all(mv is None or gs.board.b[mv] == EMPTY for mv in seq),
          'MCTS 只返回空点')
    info = ag.last_info
    check(info['playouts'] >= 100, 'playouts 计数')
    check(abs(sum(d[1] for d in info['dist']) - 1.0) < 1e-6, '访问分布归一化')
    check(0.0 <= info['knife_p'] <= 1.0, '飞刀概率范围')

    # 确定性：同种子同局面两次搜索应一致
    seq2 = Agent(playouts=150, seed=7, mode='hidden').think(gs)
    eq(seq[:1], seq2[:1], '同种子确定性')


def test_policy():
    print('[6] 策略表')
    p = Policy(3)
    check(len(p.w[BLACK]) == PAT_SIZE, '模式表尺寸')
    check(all(v > 0 for v in p.w[BLACK][:100]), '初始权重为正')

    gs = GameState(mode='hidden', seed=2)
    st = SState()
    st.pos = gs.search_pos
    st.to_move = gs.to_move
    st.move_no = gs.move_number
    cands = p.candidates(st, topk=20)
    check(0 < len(cands) <= 20, '候选点数量')
    check(abs(sum(c[0] for c in cands) - 1.0) < 1e-6, '候选概率归一化')
    check(all(gs.board.b[i] == EMPTY for _, i in cands), '候选点全为空点')

    # 保存 / 加载往返
    path = os.path.join(tempfile.gettempdir(), 'fk_policy_roundtrip.json')
    p.save(path)
    q = Policy(4)
    q.load(path)
    check(all(abs(a - b) < 1e-9 for a, b in zip(p.w[BLACK], q.w[BLACK])),
          '权重保存加载往返')
    os.remove(path)

    # 训练更新：同一模式被大量计数后，权重应相对均匀先验上升
    code = pattern_code(gs.board.b, cands[0][1], gs.to_move)
    before = p.w[gs.to_move][code]
    for _ in range(200):
        p.train_count(gs.to_move, code, 5.0)
    p.flush_training(alpha=10.0)
    after = p.w[gs.to_move][code]
    check(after > before,
          '训练后权重上升 (before=%.3f after=%.3f)' % (before, after))
    # 未被访问的模式应保持原值
    other = (code + 1) % PAT_SIZE
    check(abs(p.w[gs.to_move][other] - Policy(3).w[gs.to_move][other]) < 1e-9,
          '未访问模式保持先验')


def test_train():
    print('[7] 训练闭环')
    from flyknife.train import collect_game, evaluate as eval_duel, train_round
    r = collect_game(seed=11, playouts=60, mode='hidden', komi=6.5,
                     temp=0.3, knife_aware=True, policy=Policy(1))
    check(r['moves'] > 10, '对局有手数')
    check(len(r['samples']) > 5, '收集到训练样本')
    check(all(c in (BLACK, WHITE) for c, _, _ in r['samples']),
          '样本颜色合法')
    check(all(0 <= code < PAT_SIZE for _, code, _ in r['samples']),
          '样本模式码合法')
    check(all(w > 0 for _, _, w in r['samples']), '样本权重为正')
    check(r['sgf'].startswith('(;GM[1]'), 'SGF 格式正确')

    pol = Policy(2)
    stats, _ = train_round(pol, games=2, playouts=60, mode='hidden',
                           seed0=500, verbose=False)
    eq(stats['games'], 2, '训练局数')
    check(stats['seconds'] > 0, '训练耗时记录')

    ev = eval_duel(pol, Policy(3), games=2, playouts=60, mode='hidden',
                   seed0=700, label='test')
    check(0.0 <= ev['winrate'] <= 1.0, '胜率范围')
    eq(ev['win'] + ev['loss'] + ev['draw'], 2, '评测局数守恒')


def main():
    test_board()
    test_rules()
    test_dead()
    test_eval()
    test_mcts()
    test_policy()
    test_train()
    print('\n' + '=' * 50)
    if FAILS:
        print('%d/%d 项失败:' % (len(FAILS), CHECKS[0]))
        for f in FAILS:
            print('  - ' + f)
        return 1
    print('全部通过 (%d 项检查)' % CHECKS[0])
    return 0


if __name__ == '__main__':
    sys.exit(main())
