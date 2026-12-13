"""flyknife — 面向野狐「九路飞刀」规则的围棋 AI（零依赖纯 Python）。"""
from .board import (BLACK, EMPTY, WHITE, Board, NPAD, POINTS, to_ascii,
                    sgf_coord, to_idx)
from .rules import (GameState, IllegalMove, KNIFE_END, KNIFE_START,
                    KNIVES_PER_SIDE, knife_hazard)

__all__ = ['BLACK', 'EMPTY', 'WHITE', 'Board', 'POINTS', 'NPAD', 'to_ascii',
           'sgf_coord', 'to_idx', 'GameState', 'IllegalMove', 'knife_hazard',
           'KNIFE_START', 'KNIFE_END', 'KNIVES_PER_SIDE']
__version__ = '1.0.0'
