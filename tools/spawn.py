"""把长任务丢到后台（Windows 脱离进程），启动后立刻返回。

为什么要这个：用 PowerShell `Start-Process -PassThru` 启动会继承父进程的
stdout 管道，调用方（subprocess.run / ctx_execute）会一直等到管道 EOF，
表现为"命令卡满 10 分钟超时"，而且每次重试都会多起一份重复进程。

这里用 DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP + 独立日志文件，
父进程句柄完全断开，启动即返回 PID。

用法：
    python tools/spawn.py --log data/xxx.log -- python -m flyknife.nntrain ...
    python tools/spawn.py --log data/xxx.log --tag nntrain -- <cmd...>
"""
import argparse
import os
import subprocess
import sys
import time

DETACHED_PROCESS = 0x00000008
CREATE_NEW_PROCESS_GROUP = 0x00000200
CREATE_NO_WINDOW = 0x08000000


def spawn(cmd, log, cwd=None, tag=None):
    cwd = cwd or os.getcwd()
    os.makedirs(os.path.dirname(os.path.abspath(log)), exist_ok=True)
    f = open(log, 'a', encoding='utf-8', errors='replace')
    f.write('\n===== %s  %s\n' % (time.strftime('%m-%d %H:%M:%S'),
                                 ' '.join(cmd)))
    f.flush()
    env = dict(os.environ)
    env['PYTHONIOENCODING'] = 'utf-8'
    env['PYTHONUNBUFFERED'] = '1'
    p = subprocess.Popen(cmd, cwd=cwd, stdin=subprocess.DEVNULL,
                         stdout=f, stderr=subprocess.STDOUT, env=env,
                         creationflags=(DETACHED_PROCESS |
                                        CREATE_NEW_PROCESS_GROUP |
                                        CREATE_NO_WINDOW),
                         close_fds=True)
    if tag:
        with open(os.path.join(cwd, 'data', 'spawn_%s.pid' % tag), 'w') as g:
            g.write(str(p.pid))
    print('spawned pid=%d tag=%s log=%s' % (p.pid, tag or '-', log))
    return p.pid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--log', required=True)
    ap.add_argument('--cwd', default=None)
    ap.add_argument('--tag', default=None)
    ap.add_argument('cmd', nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd
    if cmd and cmd[0] == '--':
        cmd = cmd[1:]
    spawn(cmd, a.log, a.cwd, a.tag)


if __name__ == '__main__':
    main()
