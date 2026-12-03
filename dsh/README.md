# EL 的 dsh 面板插件

EL 的 MCP 工具由 mecha 聚合端点提供。此目录提供运行观察面板的加载入口，`src/index.ts` 是宿主挂载点，`src/client/index.ts` 加载框架面板。面板标题和端点声明位于 `mecha_site.py`。 [站点声明](../mecha_site.py) · [运行观察](../web/run_monitor/README.md)

## 构建与启动

在与 EL 并列检出的 mecha 源码中确认 `mecha/dsh-panel/` 存在。若目录布局不同，将本目录 `package.json` 的 `@mecha/dsh-panel` 本地依赖指向该路径。 [依赖声明](package.json)

```powershell
cd dsh
npm install
npm run bundle
cd ..
python -m mecha --all --root .
```

启动器应用 `cordis.patch.yml` 与 `cordis.project.patch.yml`，并加入框架的聚合端点配置。工具面与面板各用自己的发现端口。`.mcp-port` 对应 EL 工具，`.monitor-port` 对应运行观察。 [MCP 操作手册](../skills/energy-level/SKILL.md)

## 开发验证

在本目录运行 `npm test`，执行 TypeScript 类型检查并重建宿主与浏览器产物。检查面板展示时，可通过整站打开运行观察，或单独使用 EL 的小算例预览。 [本地预览](../web/run_monitor/README.md#小规模验证)
