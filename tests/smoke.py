import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from flyknife import GameState, BLACK, WHITE, to_ascii

g = GameState(seed=1, mode='hidden')
print(g.to_ascii())
print('legal', len(g.legal_moves()))
g.play(None); g.play(None)
print('after 2 passes:', g.result, g.knives_left)
