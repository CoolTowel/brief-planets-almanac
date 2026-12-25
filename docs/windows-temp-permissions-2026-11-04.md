# Windows 临时目录权限排查

## 结论

已在 Conda `almanac`（Python 3.12.16）复现：Codex 受限命令中的临时目录位于 `AppData/Local/Packages/sandbox.{...}/AC/Temp`。Python `tempfile.mkdtemp()` 使用 `os.mkdir(path, 0o700)` 创建私有目录；该环境下目录能创建，但随后写文件、建子目录及删除目录会因权限被拒绝。正式测试大量使用 `TemporaryDirectory()`，所以同一根因会表现为多项测试和清理阶段连续报错。

同一个 Python、同一种私有目录创建方式，在项目已允许写入的目录下能够正常工作；获准在限制外运行同一实验时，普通用户临时目录也全部正常。故此次失败与隔离临时目录的权限行为有关，不需要改动测试断言或计算逻辑。

## 最小实验

本地脚本 `output/permissions-diagnosis-20261104/probe.py` 不导入项目代码，只依次创建目录、写一个文件、创建子目录、列目录、读取 ACL 并清理自己的文件。没有更改权限。

| 运行环境 / 位置 | mkdir 默认模式 0o777 | mkdir 私有模式 0o700 |
| --- | --- | --- |
| 受限命令 / 项目 output 目录 | 全部成功 | 全部成功 |
| 受限命令 / 隔离临时目录 | 全部成功 | 创建、列目录成功；写入、建子目录、删除失败 |
| 限制外 / 项目 output 目录 | 全部成功 | 全部成功 |
| 限制外 / 普通用户临时目录 | 全部成功 | 全部成功 |

受限实验记录 `probe-c5d42a50.json`，限制外记录 `probe-3cb9c049.json`，均在上述本地输出目录。观察到私有模式目录的 ACL 改为 SYSTEM、Administrators、OWNER RIGHTS，不再带父目录继承的隔离身份授权；这与目录访问失败一致。具体 Windows 隔离实现的内部访问判定未进一步调试，不能据此断言所有 Windows/Python 组合都会有同样问题。

本机配置文件存在 `windows.sandbox = "unelevated"`，但这不足以确定桌面命令实际采用的隔离实现：官方文档说明桌面应用可自动优先采用 MXC，而 legacy 配置作为回退。因此本次依据实际路径和实验结果定位问题，没有直接更换该配置。

官方背景：[Windows sandbox](https://learn.chatgpt.com/docs/windows/windows-sandbox) 说明隔离层约束命令及子进程的文件系统权限，额外运行授权另由审批策略控制，并建议排查有效权限和 Windows 目录权限。该页面未直接说明本次 Python 私有临时目录兼容问题；上面的具体诊断来自本机复现。

## 项目内处理

新增 `tools/test.ps1`，从任意工作目录执行均定位本仓库，使用 Conda `almanac` 运行原有命令：

```powershell
./tools/test.ps1
```

该脚本仅在运行期间将 `TEMP`、`TMP` 指向已被 Git 忽略的 `output/test-temp/`。测试仍使用 Python 原生的私有临时目录、随机子目录及自动清理，不放宽目录 ACL，也不关闭隔离限制。脚本结束后恢复原环境变量和工作目录，并返回 unittest 的退出码。

另一处曾出现的 `UnicodeEncodeError: 'gbk'` 是 Conda 捕获和重打中文输出时的编码问题，与 `WinError 5` 权限错误不同。脚本使用 `--no-capture-output` 和进程级 `PYTHONIOENCODING=utf-8`，避免该输出路径的问题。

实际在默认受限执行环境运行该脚本：**104 项测试全部通过，19.172 秒**；未申请额外运行权限。测试结束后 `output/test-temp/` 为空。文字基线修正已保留在正式代码中；本次新增测试入口和排查文档，未修改系统设置、Python 版本或依赖版本。
