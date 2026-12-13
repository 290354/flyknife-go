"""通过 GitHub REST API 上传仓库内容（绕过 git 协议连不上 github.com:443 的问题）。

api.github.com 可达但 github.com:443 反复 reset，`git push` 无法完成。
这里用 Git Data API（blobs -> tree -> commit -> ref）逐文件上传，
效果与 push 等价，最终仓库内容与本地 git 索引一致。

用法：
    python tools/gh_push_api.py --repo 290354/flyknife-go --token <TOKEN>
"""
import argparse
import base64
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

API = 'https://api.github.com'


def req(method, path, token, body=None, timeout=180, tries=4):
    url = API + path
    data = json.dumps(body).encode() if body is not None else None
    last = None
    for k in range(tries):
        r = urllib.request.Request(url, data=data, method=method, headers={
            'Authorization': 'token ' + token,
            'Accept': 'application/vnd.github+json',
            'Content-Type': 'application/json',
            'User-Agent': 'flyknife-go-push',
        })
        try:
            with urllib.request.urlopen(r, timeout=timeout) as resp:
                raw = resp.read()
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as e:
            raw = e.read()[:400]
            # 4xx 是确定性错误，不重试（除 429）
            if e.code < 500 and e.code != 429:
                raise SystemExit('%s %s -> %d %s'
                                 % (method, path, e.code, raw.decode('utf-8', 'replace')))
            last = e
        except Exception as e:
            last = e
        time.sleep(2 + 3 * k)
    raise SystemExit('%s %s 失败: %r' % (method, path, last))


def tracked_files():
    out = subprocess.run(['git', 'ls-files', '-z'], capture_output=True).stdout
    return [p for p in out.decode('utf-8').split('\0') if p]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', required=True)
    ap.add_argument('--token', required=True)
    ap.add_argument('--branch', default='main')
    ap.add_argument('--message', default='飞刀围棋 AI：规则建模 + MCTS + 神经网络 + 自对弈闭环')
    a = ap.parse_args()

    files = tracked_files()
    print('本地跟踪文件 %d 个' % len(files), flush=True)

    # 已有同名分支就复用其 tree 作为 base（幂等重跑）
    base_tree = None
    parent = None
    try:
        ref = req('GET', '/repos/%s/git/ref/heads/%s' % (a.repo, a.branch), a.token)
        parent = ref['object']['sha']
        commit = req('GET', '/repos/%s/git/commits/%s' % (a.repo, parent), a.token)
        base_tree = commit['tree']['sha']
        print('复用已有分支 %s（base tree %s）' % (a.branch, base_tree[:8]),
              flush=True)
    except SystemExit:
        print('分支 %s 不存在' % a.branch, flush=True)

    if base_tree is None:
        # 空仓库不允许 POST /git/blobs（409 Git Repository is empty），
        # 先用 Contents API 建立首个提交（它会自行创建 blob/tree/commit）。
        seed = '.gitignore' if os.path.exists('.gitignore') else 'README.md'
        req('PUT', '/repos/%s/contents/%s' % (a.repo, seed), a.token, {
            'message': 'init: 空仓库引导提交',
            'content': base64.b64encode(open(seed, 'rb').read()).decode(),
            'branch': a.branch,
        })
        print('已创建引导提交（%s），仓库不再为空' % seed, flush=True)
        ref = req('GET', '/repos/%s/git/ref/heads/%s' % (a.repo, a.branch), a.token)
        parent = ref['object']['sha']
        commit = req('GET', '/repos/%s/git/commits/%s' % (a.repo, parent), a.token)
        base_tree = commit['tree']['sha']

    tree = []
    for i, p in enumerate(files, 1):
        blob = req('POST', '/repos/%s/git/blobs' % a.repo, a.token, {
            'content': base64.b64encode(open(p, 'rb').read()).decode(),
            'encoding': 'base64',
        })
        tree.append({'path': p.replace(os.sep, '/'), 'mode': '100644',
                     'type': 'blob', 'sha': blob['sha']})
        if i % 20 == 0 or i == len(files):
            print('  blob %d/%d' % (i, len(files)), flush=True)

    body = {'tree': tree}
    if base_tree:
        body['base_tree'] = base_tree
    t = req('POST', '/repos/%s/git/trees' % a.repo, a.token, body)
    print('tree %s' % t['sha'][:8], flush=True)

    cbody = {'message': a.message, 'tree': t['sha']}
    if parent:
        cbody['parents'] = [parent]
    c = req('POST', '/repos/%s/git/commits' % a.repo, a.token, cbody)
    print('commit %s' % c['sha'][:8], flush=True)

    if parent:
        req('PATCH', '/repos/%s/git/refs/heads/%s' % (a.repo, a.branch),
            a.token, {'sha': c['sha'], 'force': True})
    else:
        req('POST', '/repos/%s/git/refs' % a.repo, a.token,
            {'ref': 'refs/heads/' + a.branch, 'sha': c['sha']})
    print('已推送到 https://github.com/%s (branch %s)' % (a.repo, a.branch))


if __name__ == '__main__':
    main()
