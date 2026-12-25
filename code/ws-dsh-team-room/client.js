/**
 * dsh-team-room · 客户端控制条
 *
 * 用户嫌打 `/room on` 麻烦，所以把「本会话共享房间」的开关直接放到输入框上方：
 * 一条细长的 bar，左边状态点、中间文案、右边开关，点一下就能开/关。
 *
 * 这是浏览器普通脚本（不是 ESM），通过 __ModuleLoader__ 装配；
 * React 只能从 factory 的 require 里拿，不用 JSX、不引任何 @deepseek-ai/* 包。
 *
 * 尺寸与字号全部抄自已装好的同款先例 session-context-panel-3/client.js
 * （它本身就是 DSH 自带 conversation dock 的尺寸），这样这条 bar 和输入框卡片
 * 左右对齐、和相邻 dock 视觉一致，不需要运行时测量。
 */
window.__ModuleLoader__.load({
  id: '@local/dsh-team-room',
  factory(require) {
    const React = require('react')
    const h = React.createElement

    /** apply() 里捕获的插件 ctx。团队面板要用 ctx.get('uiWorkspace') 才能跳进成员会话。 */
    let pluginCtx = null

    const CSS = `
      .dtr-root { box-sizing: border-box;
        width: calc(100% - var(--dsh-composer-side-clearance) - var(--dsh-composer-side-clearance));
        max-width: var(--dsh-composer-card-max-width);
        margin: 0 auto; flex: none;
        font-family: inherit; font-size: 13px; color: var(--dsw-alias-label-primary); }
      .dtr-bar { display: flex; align-items: center; gap: 8px; width: 100%; box-sizing: border-box;
        padding: 6px 10px; border: 1px solid var(--dsw-alias-border-l1); border-radius: 10px;
        background: var(--dsw-alias-bg-layer-1); cursor: pointer; user-select: none; }
      .dtr-bar:hover { border-color: var(--dsw-alias-border-l2); }
      .dtr-bar.dtr-locked { cursor: default; }
      .dtr-dot { width: 7px; height: 7px; border-radius: 50%; flex: none; background: var(--dsw-alias-state-idle-primary); }
      .dtr-dot.dtr-on { background: var(--dsw-alias-state-success-primary); }
      .dtr-dot.dtr-error { background: var(--dsw-alias-state-error-primary); }
      .dtr-label { flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
        color: var(--dsw-alias-label-secondary); }
      .dtr-label.dtr-on { color: var(--dsw-alias-label-primary); }
      .dtr-switch { position: relative; flex: none; width: 30px; height: 18px; border-radius: 999px;
        background: var(--dsw-alias-bg-layer-2); border: 1px solid var(--dsw-alias-border-l2);
        box-sizing: border-box; cursor: pointer; transition: background .12s ease, border-color .12s ease; }
      .dtr-switch.dtr-switch-on { background: var(--dsw-alias-brand-primary); border-color: var(--dsw-alias-brand-primary); }
      .dtr-switch.dtr-locked { opacity: .55; cursor: default; }
      .dtr-switch:focus-visible { outline: 2px solid var(--dsw-alias-brand-primary); outline-offset: 2px; }
      .dtr-knob { position: absolute; top: 2px; left: 2px; width: 12px; height: 12px; border-radius: 50%;
        background: #fff; transition: transform .12s ease; }
      .dtr-switch.dtr-switch-on .dtr-knob { transform: translateX(12px); }
      .dtr-inline-error { margin: 4px 0 0; font-size: 12px; line-height: 1.4;
        color: var(--dsw-alias-state-error-primary); }
    `

    /**
     * 团队面板（「图纸」）的样式。
     *
     * **故意与上面 Bar 的 CSS 分成两份**：Bar 已经过用户实测，它的 <style> 内容
     * 必须逐字不变，所以面板自带一份，改动面板样式时不可能碰到 Bar。
     * 全部用 --dsw-* 主题 token；不确定存在的 token 一律写成 var(可能不存在, 回退)。
     */
    const TEAM_CSS = `
      .dtr-team-root { box-sizing: border-box; height: 100%; overflow: auto;
        padding: 20px 24px 32px; font-family: inherit; font-size: 13px;
        color: var(--dsw-alias-label-primary); }
      .dtr-team-head { display: flex; align-items: flex-start; gap: 12px; }
      .dtr-team-heading { flex: 1; min-width: 0; }
      .dtr-team-title { margin: 0; font-size: 18px; font-weight: 600; line-height: 1.3; }
      .dtr-team-summary { margin-top: 4px; font-size: 12px; line-height: 1.5;
        color: var(--dsw-alias-label-secondary); overflow: hidden; text-overflow: ellipsis; }
      .dtr-team-refresh { flex: none; padding: 4px 12px; border-radius: 8px;
        border: 1px solid var(--dsw-alias-border-l2); background: transparent;
        color: var(--dsw-alias-label-primary); font: inherit; cursor: pointer; }
      .dtr-team-refresh:hover { border-color: var(--dsw-alias-label-secondary); }
      .dtr-team-refresh:disabled { opacity: .5; cursor: default; }
      .dtr-team-list { display: flex; flex-direction: column; gap: 8px; margin-top: 16px; }
      .dtr-team-card { display: flex; align-items: stretch; box-sizing: border-box;
        border: 1px solid var(--dsw-alias-border-l1); border-radius: 10px;
        background: var(--dsw-alias-bg-layer-1); overflow: hidden; }
      .dtr-team-stripe { width: 3px; flex: none; background: var(--dsw-alias-state-idle-primary); }
      .dtr-team-stripe.dtr-st-running { background: var(--dsw-alias-state-success-primary); }
      .dtr-team-stripe.dtr-st-inactive { background: var(--dsw-alias-state-idle-primary); }
      .dtr-team-stripe.dtr-st-provisioning {
        background: var(--dsw-alias-state-warning-primary, var(--dsw-alias-brand-primary)); }
      .dtr-team-stripe.dtr-st-failed { background: var(--dsw-alias-state-error-primary); }
      .dtr-team-main { flex: 1; min-width: 0; padding: 10px 12px; }
      .dtr-team-row { display: flex; align-items: center; gap: 8px; min-width: 0; }
      .dtr-team-name { font-weight: 600; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
      .dtr-team-badge { flex: none; padding: 1px 6px; border-radius: 999px; font-size: 11px;
        border: 1px solid var(--dsw-alias-border-l2); color: var(--dsw-alias-label-secondary); }
      .dtr-team-badge.dtr-badge-lead {
        border-color: var(--dsw-alias-brand-primary); color: var(--dsw-alias-brand-primary); }
      .dtr-team-status { flex: none; margin-left: auto; font-size: 12px;
        color: var(--dsw-alias-label-secondary); }
      .dtr-team-desc { margin-top: 4px; font-size: 12px; color: var(--dsw-alias-label-secondary);
        overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
      .dtr-team-meta { margin-top: 4px; font-size: 11px; color: var(--dsw-alias-label-secondary); }
      .dtr-team-diag { margin-top: 6px; font-size: 12px; line-height: 1.5;
        color: var(--dsw-alias-state-error-primary); }
      .dtr-team-actions { flex: none; display: flex; flex-direction: column; gap: 6px;
        justify-content: center; padding: 10px 12px; }
      .dtr-team-btn { padding: 4px 12px; border-radius: 8px; white-space: nowrap;
        border: 1px solid var(--dsw-alias-border-l2); background: transparent;
        color: var(--dsw-alias-label-primary); font: inherit; cursor: pointer; }
      .dtr-team-btn:hover { border-color: var(--dsw-alias-label-secondary); }
      .dtr-team-btn.dtr-primary {
        border-color: var(--dsw-alias-brand-primary); color: var(--dsw-alias-brand-primary); }
      .dtr-team-btn:disabled { opacity: .5; cursor: default; }
      .dtr-team-compose { margin-top: 8px; }
      .dtr-team-textarea { width: 100%; box-sizing: border-box; resize: vertical; min-height: 64px;
        padding: 8px 10px; border: 1px solid var(--dsw-alias-border-l2); border-radius: 8px;
        background: var(--dsw-alias-bg-base); color: var(--dsw-alias-label-primary);
        font: inherit; line-height: 1.5; outline: none; }
      .dtr-team-textarea:focus { border-color: var(--dsw-alias-brand-primary); }
      .dtr-team-compose-row { display: flex; align-items: center; gap: 8px; margin-top: 6px; }
      .dtr-team-note { margin-top: 6px; font-size: 12px; line-height: 1.4;
        color: var(--dsw-alias-label-secondary); }
      .dtr-team-note.dtr-ok { color: var(--dsw-alias-state-success-primary); }
      .dtr-team-note.dtr-bad { color: var(--dsw-alias-state-error-primary); }
      .dtr-team-empty { margin-top: 16px; padding: 24px; text-align: center; line-height: 1.6;
        border: 1px dashed var(--dsw-alias-border-l1); border-radius: 10px;
        color: var(--dsw-alias-label-secondary); }
      .dtr-team-error { margin-top: 16px; font-size: 12px; line-height: 1.6;
        color: var(--dsw-alias-state-error-primary); }
      .dtr-team-retry { margin-top: 8px; }
      .dtr-team-stripe.dtr-st-needs {
        background: var(--dsw-alias-state-warning-primary, var(--dsw-alias-brand-primary)); }
      .dtr-team-badge.dtr-badge-needs {
        border-color: var(--dsw-alias-state-warning-primary, var(--dsw-alias-brand-primary));
        color: var(--dsw-alias-state-warning-primary, var(--dsw-alias-brand-primary)); }
      .dtr-team-status.dtr-status-needs {
        color: var(--dsw-alias-state-warning-primary, var(--dsw-alias-brand-primary)); }
      .dtr-team-needs { margin-top: 4px; font-size: 12px; line-height: 1.5;
        color: var(--dsw-alias-state-warning-primary, var(--dsw-alias-brand-primary)); }
      .dtr-team-report { margin-top: 4px; font-size: 11px; color: var(--dsw-alias-label-secondary);
        overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
      .dtr-team-alert {
        color: var(--dsw-alias-state-warning-primary, var(--dsw-alias-brand-primary)); }
      .dtr-graph { display: block; width: 100%; height: 240px; margin-top: 12px; }
      .dtr-graph-node { cursor: pointer; }
      .dtr-graph-node:focus-visible { outline: 2px solid var(--dsw-alias-brand-primary); outline-offset: 2px; }
      .dtr-node { stroke: var(--dsw-alias-bg-layer-1); stroke-width: 2px; }
      .dtr-node-running { fill: var(--dsw-alias-state-success-primary); }
      .dtr-node-inactive { fill: var(--dsw-alias-state-idle-primary); }
      .dtr-node-provisioning { fill: var(--dsw-alias-state-warning-primary, var(--dsw-alias-brand-primary)); }
      .dtr-node-failed { fill: var(--dsw-alias-state-error-primary); }
      .dtr-node-needs { fill: var(--dsw-alias-state-warning-primary, var(--dsw-alias-brand-primary)); }
      .dtr-node-halo { fill: none; stroke-width: 2px;
        stroke: var(--dsw-alias-state-warning-primary, var(--dsw-alias-brand-primary)); }
      .dtr-node-label { fill: var(--dsw-alias-label-secondary); font-size: 11px; text-anchor: middle; }
      .dtr-edge { fill: none; stroke-width: 1.5px; }
      .dtr-edge-up { stroke: var(--dsw-alias-brand-primary); }
      .dtr-edge-down { stroke: var(--dsw-alias-label-secondary); }
      .dtr-edge-directed { stroke: var(--dsw-alias-state-success-primary); }
      .dtr-arrow-up { fill: var(--dsw-alias-brand-primary); }
      .dtr-arrow-down { fill: var(--dsw-alias-label-secondary); }
      .dtr-arrow-directed { fill: var(--dsw-alias-state-success-primary); }
      .dtr-team-wake { flex: none; margin-right: 8px; padding: 4px 12px; border-radius: 8px;
        border: 1px solid var(--dsw-alias-border-l2); background: transparent;
        color: var(--dsw-alias-label-primary); font: inherit; cursor: pointer; }
      .dtr-team-wake:hover { border-color: var(--dsw-alias-label-secondary); }
      .dtr-team-wake:disabled { opacity: .5; cursor: default; }
    `

    /** 会话 id：先例同款优先级，最后从 URL 里捞 session-<uuid>。 */
    function resolveSessionId(props) {
      const candidates = [
        props && props.session && props.session.sessionId,
        props && props.session && props.session.id,
        props && props.sessionId,
        props && props.id,
        props && props.owner && props.owner.sessionId,
        props && props.owner && props.owner.session && props.owner.session.id,
      ]
      for (const candidate of candidates) {
        if (typeof candidate === 'string' && candidate.length > 0) return candidate
      }
      try {
        const match = String(location.href).match(/session-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}/)
        if (match) return match[0]
      } catch {}
      return ''
    }

    /** Host 路由的 origin：全局变量 → location.origin → 兜底固定端口。 */
    function apiBase() {
      try {
        const origin = window.__DSH_TEAM_ROOM_ORIGIN__
        if (typeof origin === 'string' && origin.length > 0) return origin
      } catch {}
      try {
        if (location.protocol === 'http:' || location.protocol === 'https:') return location.origin
      } catch {}
      return 'http://127.0.0.1:38354'
    }

    const messageOf = (cause) => (cause instanceof Error ? cause.message : String(cause))

    /** 任何异常都必须在这里变成 rejected promise，绝不能冒泡到组件渲染里。 */
    function requestJson(url, init) {
      // 用 Promise.resolve().then(...) 包住 fetch 调用：这样连 fetch 自身同步抛错
      // （比如 URL 非法）也会变成 rejection，照样被下面的 .catch 接住，不会穿透到渲染。
      return Promise.resolve()
        .then(() => fetch(url, init))
        .then((response) => response.json())
        .then((value) => {
          if (!value || typeof value !== 'object') throw new Error('响应不是 JSON 对象')
          if (value.ok !== true) throw new Error(typeof value.error === 'string' && value.error ? value.error : '请求失败')
          return value
        })
    }

    function fetchState(sessionId) {
      return requestJson(`${apiBase()}/team-room/state?sessionId=${encodeURIComponent(sessionId)}`, { cache: 'no-store' })
    }

    function postState(sessionId, enabled) {
      return requestJson(`${apiBase()}/team-room/set`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ sessionId, enabled }),
      })
    }

    /** 团队成员清单（含 id/name/role/status/description/model/diagnostics）。 */
    function fetchTeam(sessionId) {
      return requestJson(`${apiBase()}/team-room/team?sessionId=${encodeURIComponent(sessionId)}`, { cache: 'no-store' })
    }

    /** 给某个成员单独发一条消息（面板卡片上的「发消息」）。 */
    function postSay(sessionId, target, text) {
      return requestJson(`${apiBase()}/team-room/say`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ sessionId, target, text }),
      })
    }

    /** 一键唤醒：targets 是空闲成员的名字数组。 */
    function postWake(sessionId, targets) {
      return requestJson(`${apiBase()}/team-room/wake`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ sessionId, targets }),
      })
    }

    /** 单卡停止：打断该成员当前这一轮（不清空它的收件箱）。 */
    function postStop(sessionId, target) {
      return requestJson(`${apiBase()}/team-room/stop`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ sessionId, target }),
      })
    }

    // ---- 连线图的确定性几何 ----
    // 画布用固定 viewBox（W/H 都是 viewBox 单位，不是像素），这样坐标可以被逐点断言。
    // 注意：公式 max(cy) = 0.72H + R 且 R = 0.34·min(W,H) = 0.34H ⇒ 1.06H，
    // 结构性溢出 6%，所以 viewBox 高度必须比公式里的 H 多留余量，
    // 否则最后一个 teammate 的节点会掉到画布外被裁掉。
    const GRAPH_W = 600 // 公式里的 W
    const GRAPH_H = 240 // 公式里的 H（布局高度）
    const GRAPH_VIEW_H = 300 // viewBox 高度：兜住 1.06H 的溢出 + 名字标签
    const GRAPH_R = Math.min(GRAPH_W, GRAPH_H) * 0.34 // 81.6
    const GRAPH_ARC_CY = GRAPH_H * 0.72 // 172.8
    const LEAD_Y = 44 // lead 节点「正上方居中」的固定 y
    const NODE_R = 14
    const NAME_MAX = 10 // 节点标签最长 10 字

    /** 保留两位小数：Math.sin(2π) 这类浮点尾巴会让坐标不稳定，也让断言不可读。 */
    const round2 = (value) => Math.round(value * 100) / 100

    /** θ 从 180° 均分到 360°；只有一个 teammate 时取区间中点 270°（否则要除以 0）。 */
    const arcAngle = (index, count) => {
      const degree = count <= 1 ? 270 : 180 + (index * 180) / (count - 1)
      return (degree * Math.PI) / 180
    }

    /** 节点标签：按字符（不是 UTF-16 码元）截断到 10 字。 */
    const clipName = (name) => {
      const chars = [...name]
      return chars.length <= NAME_MAX ? name : `${chars.slice(0, NAME_MAX).join('')}…`
    }

    /** route 归到三种颜色之一；down / broadcast / 未知 共用一条色。 */
    const routeKey = (route) => (route === 'up' ? 'up' : route === 'directed' ? 'directed' : 'down')

    /** 状态 → 节点填充类；needsYou 优先级最高。 */
    const nodeFillKey = (member) => {
      if (member.needsYou) return 'needs'
      return ['running', 'inactive', 'provisioning', 'failed'].includes(member.status) ? member.status : 'inactive'
    }

    /**
     * 把一条 member 行归一成一个稳定对象，供卡片与连线图共用（只归一一次）。
     * Host 返回的 members 可能有 null 行、缺字段、错类型，这里全部兜住。
     */
    function normalizeMember(member, index) {
      const entry = member !== null && typeof member === 'object' ? member : {}
      const report = entry.lastReport !== null && typeof entry.lastReport === 'object' ? entry.lastReport : null
      const diagnostics = Array.isArray(entry.diagnostics)
        ? entry.diagnostics.filter((item) => typeof item === 'string' && item.length > 0)
        : []
      const metaBits = []
      if (typeof entry.model === 'string' && entry.model) metaBits.push(entry.model)
      if (typeof entry.provider === 'string' && entry.provider) metaBits.push(entry.provider)
      if (typeof entry.context === 'string' && entry.context) metaBits.push(entry.context)
      return {
        index,
        id: typeof entry.id === 'string' ? entry.id : '',
        // rawName 是「真的名字」，可能是空串；name 是给人看的兜底文案。
        // 发给 Host 的 target 必须用 rawName，否则会把 '(未命名)' 当成成员名发出去。
        rawName: typeof entry.name === 'string' ? entry.name : '',
        name: typeof entry.name === 'string' && entry.name.length > 0 ? entry.name : '(未命名)',
        role: entry.role === 'lead' ? 'lead' : 'teammate',
        status: typeof entry.status === 'string' ? entry.status : '',
        description: typeof entry.description === 'string' ? entry.description : '',
        metaBits,
        diagnostics,
        needsYou: entry.needsYou === true,
        report,
        reportSeq: report && Number.isFinite(report.seq) ? report.seq : null,
        reportTo: report && Array.isArray(report.to)
          ? report.to.filter((item) => typeof item === 'string' && item.length > 0)
          : [],
        reportRoute: report && typeof report.route === 'string' ? report.route : '',
        reportNeeds: report && typeof report.needs === 'string' && report.needs.length > 0 ? report.needs : '',
        reportText: report && typeof report.text === 'string' ? report.text : '',
      }
    }

    /**
     * 一条边的两端要缩到节点圆外：直接把线画到圆心的话，
     * 箭头会被后画的节点圆整个盖住，等于看不见箭头。
     * 起点缩 16（=r+2），终点缩 18（=r+4，给 marker 留位置）。
     */
    function edgeEnds(from, to) {
      const dx = to.x - from.x
      const dy = to.y - from.y
      const length = Math.sqrt(dx * dx + dy * dy) || 1
      const ux = dx / length
      const uy = dy / length
      return {
        x1: round2(from.x + ux * (NODE_R + 2)),
        y1: round2(from.y + uy * (NODE_R + 2)),
        x2: round2(to.x - ux * (NODE_R + 4)),
        y2: round2(to.y - uy * (NODE_R + 4)),
      }
    }

    /** 更新 marker 的 id 前缀，避免与页面上其它 SVG 撞 id。 */
    const ARROW_ID = (key) => `dtr-arrow-${key}`

    function Bar(props) {
      const sessionId = resolveSessionId(props)
      const [enabled, setEnabled] = React.useState(false)
      // 已识别会话时首帧就是 loading：在拿到 Host 的真值之前不谎报「未开启」。
      const [status, setStatus] = React.useState(sessionId ? 'loading' : 'idle')
      const [readError, setReadError] = React.useState('')
      const [saveError, setSaveError] = React.useState('')
      const [info, setInfo] = React.useState(null)

      /**
       * 请求令牌：每次发起请求自增，只有「最新一次」的响应才允许写状态。
       * effect 的 cleanup 也自增一次，于是卸载后或会话切换后到达的旧响应会被丢弃，
       * 不需要额外的 mounted 标记，也不会在卸载后 setState。
       */
      const requestRef = React.useRef(0)

      const load = (sid) => {
        const token = (requestRef.current += 1)
        setStatus('loading')
        setReadError('')
        fetchState(sid)
          .then((value) => {
            if (token !== requestRef.current) return
            setInfo(value)
            setEnabled(value.enabled === true)
            setStatus('idle')
          })
          .catch((cause) => {
            if (token !== requestRef.current) return
            setReadError(messageOf(cause))
            setStatus('error')
          })
      }

      // 挂载时拉一次 state；sessionId 变化或卸载时让在途响应失效。
      React.useEffect(() => {
        if (!sessionId) return undefined
        load(sessionId)
        return () => { requestRef.current += 1 }
      }, [sessionId])

      const locked = !sessionId || status === 'error'

      const toggle = () => {
        if (locked || status === 'loading' || status === 'saving') return
        const next = !enabled
        setEnabled(next) // 乐观更新：先按用户的意图显示，失败再回滚
        setSaveError('')
        setStatus('saving')
        const token = (requestRef.current += 1)
        postState(sessionId, next)
          .then((value) => {
            if (token !== requestRef.current) return
            setInfo(value)
            setEnabled(value.enabled === true)
            setStatus('idle')
          })
          .catch((cause) => {
            if (token !== requestRef.current) return
            setEnabled(!next) // 回滚到点之前的状态
            setSaveError(`切换失败：${messageOf(cause)}`)
            setStatus('idle')
          })
      }

      // bar 整条可点（鼠标的方便路径）；键盘路径由右侧 role="switch" 承担。
      const onBarClick = () => {
        if (!sessionId) return
        if (status === 'error') { load(sessionId); return } // 失败态：点一下重试
        toggle()
      }

      const summary = !sessionId
        ? '团队房间 · 未识别当前会话'
        : status === 'loading'
          ? '团队房间 · 读取中…'
          : status === 'error'
            ? `团队房间 · 读取失败：${readError}`
            : enabled
              ? '团队房间 · 已开启'
              : '团队房间 · 未开启（点这里打开）'

      const memberCount = info && Array.isArray(info.members) ? info.members.length : null
      const facts = []
      if (memberCount !== null) facts.push(`${memberCount} 个成员`)
      if (info && Number.isFinite(info.posted)) facts.push(`已发言 ${info.posted} 条`)
      if (info && Number.isFinite(info.retained)) facts.push(`保留 ${info.retained} 条`)
      const title = facts.length > 0 ? `共享房间：${facts.join('，')}` : '本会话的共享房间'

      return h('div', { className: 'dtr-root' },
        h('style', null, CSS),
        h('div', {
          className: `dtr-bar${locked ? ' dtr-locked' : ''}`,
          onClick: onBarClick,
          title,
        },
          h('span', {
            className: `dtr-dot${status === 'error' ? ' dtr-error' : enabled ? ' dtr-on' : ''}`,
            'aria-hidden': true,
          }),
          h('span', { className: `dtr-label${enabled ? ' dtr-on' : ''}` }, summary),
          h('span', {
            className: `dtr-switch${enabled ? ' dtr-switch-on' : ''}${locked ? ' dtr-locked' : ''}`,
            role: 'switch',
            'aria-checked': enabled,
            'aria-disabled': locked,
            'aria-label': enabled ? '关闭本会话的共享房间' : '打开本会话的共享房间',
            tabIndex: 0,
            title: enabled ? '点击关闭：之后房间不再投递' : '点击打开：房间开始投递成员发言',
            onClick: (event) => {
              event.stopPropagation()
              toggle()
            },
            onKeyDown: (event) => {
              if (event.key === 'Enter' || event.key === ' ') {
                event.stopPropagation()
                event.preventDefault()
                toggle()
              }
            },
          }, h('span', { className: 'dtr-knob' })),
        ),
        saveError ? h('div', { className: 'dtr-inline-error' }, saveError) : null,
      )
    }

    // ---- 侧栏图标：注册一个 sidebar.panellist 条目，侧栏自己生成按钮并切换主面板 ----

    /** ownerProps 是 { size, active }。画 1:1 的 SVG，颜色跟随 currentColor（由侧栏决定）。 */
    function TeamIcon(props) {
      const size = props && typeof props.size === 'number' && props.size > 0 ? props.size : 16
      const active = Boolean(props && props.active === true)
      return h('svg', {
        width: size, height: size, viewBox: '0 0 24 24', fill: 'none',
        stroke: 'currentColor', strokeWidth: active ? 2 : 1.6,
        strokeLinecap: 'round', strokeLinejoin: 'round',
        'aria-hidden': true, focusable: false,
      },
        h('circle', { cx: 12, cy: 5.5, r: 2.6 }),
        h('circle', { cx: 5.5, cy: 17, r: 2.6 }),
        h('circle', { cx: 18.5, cy: 17, r: 2.6 }),
        h('line', { x1: 10.6, y1: 7.9, x2: 6.9, y2: 14.5 }),
        h('line', { x1: 13.4, y1: 7.9, x2: 17.1, y2: 14.5 }),
        h('line', { x1: 8.2, y1: 17, x2: 15.8, y2: 17 }),
      )
    }

    // ---- 团队面板（「图纸」）：成员卡片 ----

    const STATUS_TEXT = Object.freeze({
      running: '运行中', inactive: '空闲', provisioning: '正在创建', failed: '已失败',
    })
    const statusTextOf = (status) => (STATUS_TEXT[status] !== undefined ? STATUS_TEXT[status] : '未知')

    /**
     * main 是 keyed 插槽、root 作用域，面板拿不到任何 session 绑定 props，
     * 所以会话 id 只能自己找：把**空 props** 喂给 bar 用的那套 resolveSessionId，
     * 它会跳过全部 props 候选、只走 URL 正则那一段——不复制代码，也不改那条已验证路径。
     */
    function TeamBoard() {
      const sessionId = resolveSessionId({})
      const [state, setState] = React.useState({
        status: sessionId ? 'loading' : 'nosession', error: '', data: null,
      })
      const [reloadSeq, setReloadSeq] = React.useState(0)
      const [openFor, setOpenFor] = React.useState('')
      const [draft, setDraft] = React.useState('')
      // 每张卡片只留一个回执行：发消息与停止共用，后发生的动作覆盖先前的。
      const [cardNote, setCardNote] = React.useState(null)
      const [wakeResult, setWakeResult] = React.useState(null)
      // 读列表 / 发消息 / 停止 / 一键唤醒各用一个令牌：任何一个都不能把在途的其它请求作废。
      const loadRef = React.useRef(0)
      const sendRef = React.useRef(0)
      const stopRef = React.useRef(0)
      const wakeRef = React.useRef(0)

      const load = (sid) => {
        const token = (loadRef.current += 1)
        // 刷新时保留旧 data：列表不闪空，状态由 summary 里的按钮文案体现。
        setState((prev) => ({ status: 'loading', error: '', data: prev.data }))
        fetchTeam(sid)
          .then((value) => {
            if (token !== loadRef.current) return
            setState({ status: 'ready', error: '', data: value })
          })
          .catch((cause) => {
            if (token !== loadRef.current) return
            setState((prev) => ({ status: 'error', error: messageOf(cause), data: prev.data }))
          })
      }

      React.useEffect(() => {
        if (!sessionId) return undefined
        load(sessionId)
        return () => { loadRef.current += 1 }
      }, [sessionId, reloadSeq])

      const data = state.data
      const members = data && Array.isArray(data.members) ? data.members : []

      const workspace = pluginCtx && typeof pluginCtx.get === 'function' ? pluginCtx.get('uiWorkspace') : undefined
      const canOpen = Boolean(workspace && typeof workspace.openSession === 'function')
      const openReason = canOpen ? '' : '当前客户端没有可用的 uiWorkspace.openSession，无法跳转会话'

      const openSession = (nm) => {
        if (!canOpen) return
        try {
          workspace.openSession(nm.id)
        } catch (cause) {
          setCardNote({ target: nm.name, status: 'error', message: `打开会话失败：${messageOf(cause)}` })
        }
      }

      /** 点连线图上的节点 = 滚到那张卡片（不在这里再开一次会话）。 */
      const scrollToCard = (index) => {
        try {
          const el = typeof document !== 'undefined' && document !== null
            ? document.getElementById(`dtr-team-card-${index}`)
            : null
          if (el && typeof el.scrollIntoView === 'function') {
            el.scrollIntoView({ block: 'center', behavior: 'smooth' })
          }
        } catch {
          // 拿不到 DOM 就算了：这只是便利跳转，不能让它把整个面板弄崩。
        }
      }

      const send = (nm) => {
        if (nm.rawName === '') {
          setCardNote({ target: nm.name, status: 'error', message: '该成员没有可用的名字，无法发送。' })
          return
        }
        const text = draft.trim()
        if (text === '') {
          setCardNote({ target: nm.name, status: 'error', message: '内容不能为空。' })
          return
        }
        setCardNote({ target: nm.name, status: 'sending', message: '' })
        const token = (sendRef.current += 1)
        postSay(sessionId, nm.rawName, text)
          .then((value) => {
            if (token !== sendRef.current) return
            setCardNote({ target: nm.name, status: 'done', message: `已送达 ${nm.name}` })
            setOpenFor('')
            setDraft('')
            setReloadSeq((n) => n + 1) // 对方可能刚被唤醒，顺手刷新成员状态
          })
          .catch((cause) => {
            if (token !== sendRef.current) return
            setCardNote({ target: nm.name, status: 'error', message: `发送失败：${messageOf(cause)}` })
          })
      }

      /** 单卡停止：只打断这一个成员当前这一轮，不动它的收件箱。 */
      const stop = (nm) => {
        if (nm.rawName === '') {
          setCardNote({ target: nm.name, status: 'error', message: '该成员没有可用的名字，无法停止。' })
          return
        }
        setCardNote({ target: nm.name, status: 'sending', message: '' })
        const token = (stopRef.current += 1)
        postStop(sessionId, nm.rawName)
          .then((value) => {
            if (token !== stopRef.current) return
            const previous = typeof value.previousStatus === 'string' ? value.previousStatus : 'running'
            setCardNote({
              target: nm.name,
              status: 'done',
              message: `已停止 ${nm.name}（停止前状态：${previous}）`,
            })
            setReloadSeq((n) => n + 1) // 停完状态会变，刷新一次
          })
          .catch((cause) => {
            if (token !== stopRef.current) return
            setCardNote({ target: nm.name, status: 'error', message: `停止失败：${messageOf(cause)}` })
          })
      }

      /** 一键唤醒：targets = 所有空闲成员的名字。 */
      const wake = (targets) => {
        if (targets.length === 0) return
        setWakeResult({ status: 'sending', message: '', failed: [] })
        const token = (wakeRef.current += 1)
        postWake(sessionId, targets)
          .then((value) => {
            if (token !== wakeRef.current) return
            const sent = Array.isArray(value.sent) ? value.sent : []
            const failed = Array.isArray(value.failed)
              ? value.failed.filter((item) => item !== null && typeof item === 'object')
              : []
            setWakeResult({
              status: failed.length > 0 ? 'error' : 'done',
              message: `已唤醒 ${sent.length} 个`,
              failed: failed.map((item) => ({
                target: typeof item.target === 'string' ? item.target : '(未知)',
                reason: typeof item.reason === 'string' ? item.reason : '未知原因',
              })),
            })
            setReloadSeq((n) => n + 1)
          })
          .catch((cause) => {
            if (token !== wakeRef.current) return
            setWakeResult({ status: 'error', message: `唤醒失败：${messageOf(cause)}`, failed: [] })
          })
      }

      const parts = [sessionId ? `会话 ${sessionId}` : '未识别当前会话']
      if (data) {
        parts.push(`${members.length} 个成员`)
        parts.push(data.enabled === true ? '房间已开启' : '房间未开启')
        if (Number.isFinite(data.posted)) parts.push(`累计发言 ${data.posted} 条`)
        if (typeof data.callerName === 'string' && data.callerName) parts.push(`我是 ${data.callerName}`)
      }
      const summaryBase = parts.join(' · ')
      // 只归一一次：卡片与连线图共用同一份 roster，避免两处各算一遍、各自漂移。
      const roster = members.map(normalizeMember)
      // 有几张卡 needsYou 就在汇总行尾追加一段橙色提醒（只数 Host 给的布尔）。
      const needsCount = roster.filter((nm) => nm.needsYou).length
      const summaryAlert = needsCount > 0 ? `${needsCount} 项在等你` : ''
      const summaryTitle = summaryAlert ? `${summaryBase} · ${summaryAlert}` : summaryBase

      // 一键唤醒只针对真的空闲成员，且 target 必须用真名字（不是 '(未命名)' 兜底文案）。
      const idleNames = roster
        .filter((nm) => nm.status === 'inactive' && nm.rawName !== '')
        .map((nm) => nm.rawName)
      const wakeBusy = Boolean(wakeResult && wakeResult.status === 'sending')

      // ---- 连线图：几何全部由常量决定，坐标可被逐点断言 ----
      const leadIndex = roster.length > 0 ? roster.findIndex((nm) => nm.role === 'lead') : -1
      const archers = roster.filter((nm) => nm.index !== leadIndex)
      const positionOf = (nm) => {
        if (nm.index === leadIndex) return { x: round2(GRAPH_W / 2), y: LEAD_Y }
        const angle = arcAngle(archers.indexOf(nm), archers.length)
        return {
          x: round2(GRAPH_W / 2 + GRAPH_R * Math.sin(angle)),
          y: round2(GRAPH_ARC_CY + GRAPH_R * Math.cos(angle)),
        }
      }
      const positionByMember = new Map(roster.map((nm) => [nm, positionOf(nm)]))
      // to 里给的是名字，所以按名字解析；同名成员只认第一个。
      const byName = new Map()
      for (const nm of roster) if (!byName.has(nm.name)) byName.set(nm.name, nm)

      const edges = []
      const edgeKeys = new Set()
      for (const nm of roster) {
        if (nm.report === null || nm.reportTo.length === 0) continue
        const from = positionByMember.get(nm)
        for (const targetName of nm.reportTo) {
          const target = byName.get(targetName)
          if (target === undefined) continue // to 里出现不在成员表里的名字 → 跳过这条边
          if (target === nm) continue // 自环是零长度线，画不出来也没意义
          const key = `${nm.name}>${target.name}` // A→B 与 B→A 是两条不同的边
          if (edgeKeys.has(key)) continue // 同一个 from→to 只画一条
          edgeKeys.add(key)
          const to = positionByMember.get(target)
          edges.push(Object.assign({ key, route: routeKey(nm.reportRoute) }, edgeEnds(from, to)))
        }
      }

      const graph = roster.length > 0
        ? h('svg', {
          className: 'dtr-graph',
          viewBox: `0 0 ${GRAPH_W} ${GRAPH_VIEW_H}`,
          preserveAspectRatio: 'xMidYMin meet',
          role: 'img',
          'aria-label': `团队连线图：${roster.length} 个成员，${edges.length} 条汇报连线`,
        },
          h('defs', null, ['up', 'down', 'directed'].map((key) => h('marker', {
            key: ARROW_ID(key),
            id: ARROW_ID(key),
            viewBox: '0 0 10 10',
            refX: 9,
            refY: 5,
            markerWidth: 10,
            markerHeight: 10,
            markerUnits: 'userSpaceOnUse',
            orient: 'auto',
          }, h('path', { className: `dtr-arrow-${key}`, d: 'M 0 0 L 10 5 L 0 10 z' })))),
          // 边先画、节点后画：否则圆会盖住线的端点。
          edges.map((edge) => h('line', {
            key: `edge-${edge.key}`,
            className: `dtr-edge dtr-edge-${edge.route}`,
            x1: edge.x1,
            y1: edge.y1,
            x2: edge.x2,
            y2: edge.y2,
            markerEnd: `url(#${ARROW_ID(edge.route)})`,
          })),
          roster.map((nm) => {
            const pos = positionByMember.get(nm)
            return h('g', {
              key: `node-${nm.index}`,
              className: 'dtr-graph-node',
              role: 'button',
              tabIndex: 0,
              'aria-label': `${nm.name}（${statusTextOf(nm.status)}）`,
              onClick: () => scrollToCard(nm.index),
              onKeyDown: (event) => {
                if (event.key === 'Enter' || event.key === ' ') {
                  event.preventDefault()
                  scrollToCard(nm.index)
                }
              },
            },
              nm.needsYou ? h('circle', { className: 'dtr-node-halo', cx: pos.x, cy: pos.y, r: NODE_R + 5 }) : null,
              h('circle', {
                className: `dtr-node dtr-node-${nodeFillKey(nm)}`,
                cx: pos.x,
                cy: pos.y,
                r: NODE_R,
              }),
              h('text', {
                className: 'dtr-node-label',
                x: pos.x,
                y: round2(pos.y + NODE_R + 14),
              }, clipName(nm.name)),
            )
          }),
        )
        : null

      const wakeNote = wakeResult && wakeResult.status !== 'sending'
        ? h('div', {
          className: `dtr-team-note${wakeResult.status === 'done' ? ' dtr-ok' : ' dtr-bad'}`,
        },
          wakeResult.message,
          wakeResult.failed.length > 0
            ? ` · ${wakeResult.failed.map((item) => `${item.target}（${item.reason}）`).join('；')}`
            : '')
        : null

      const cardOf = (nm) => {
        const isOpen = openFor === nm.name
        const note = cardNote && cardNote.target === nm.name ? cardNote : null
        const busy = Boolean(note && note.status === 'sending')

        return h('div', {
          className: 'dtr-team-card',
          key: String(nm.id || nm.name || nm.index),
          id: `dtr-team-card-${nm.index}`, // 连线图的节点靠这个 id 滚过来
        },
          // needsYou 的橙色条优先于四态色条：这是四态之外唯一缺的那一态（「等你」）。
          h('div', {
            className: `dtr-team-stripe ${nm.needsYou ? 'dtr-st-needs' : `dtr-st-${nm.status}`}`,
            'aria-hidden': true,
          }),
          h('div', { className: 'dtr-team-main' },
            h('div', { className: 'dtr-team-row' },
              h('span', { className: 'dtr-team-name' }, nm.name),
              nm.needsYou ? h('span', { className: 'dtr-team-badge dtr-badge-needs' }, '需要你') : null,
              h('span', { className: `dtr-team-badge${nm.role === 'lead' ? ' dtr-badge-lead' : ''}` }, nm.role),
              h('span', {
                className: `dtr-team-status${nm.needsYou ? ' dtr-status-needs' : ''}`,
              }, nm.needsYou ? '等你' : statusTextOf(nm.status)),
            ),
            nm.reportNeeds ? h('div', { className: 'dtr-team-needs', title: nm.reportNeeds }, nm.reportNeeds) : null,
            nm.description ? h('div', { className: 'dtr-team-desc', title: nm.description }, nm.description) : null,
            nm.metaBits.length > 0 ? h('div', { className: 'dtr-team-meta' }, nm.metaBits.join(' · ')) : null,
            nm.diagnostics.length > 0 ? h('div', { className: 'dtr-team-diag' }, nm.diagnostics.join('；')) : null,
            // 「汇报给谁」= 连线的最小可见形式：最近一次汇报被投递给了哪些人。
            nm.report
              ? h('div', {
                className: 'dtr-team-report',
                title: nm.reportText.length > 0 ? nm.reportText.slice(0, 300) : undefined,
              }, `最近汇报 #${nm.reportSeq !== null ? nm.reportSeq : '?'} → ${nm.reportTo.length > 0 ? nm.reportTo.join('、') : '(未投递)'}`)
              : null,
            // 回执放在**卡片层**、不在输入框块里：成功后输入框要收起，
            // 若回执跟着一起消失，「已送达 X」就永远看不到（这是实测抓到的缺陷）。
            note && note.status !== 'sending'
              ? h('div', {
                className: `dtr-team-note${note.status === 'done' ? ' dtr-ok' : ' dtr-bad'}`,
              }, note.message)
              : null,
            isOpen
              ? h('div', { className: 'dtr-team-compose' },
                h('textarea', {
                  className: 'dtr-team-textarea',
                  value: draft,
                  placeholder: `给 ${nm.name} 发一条消息…`,
                  onChange: (event) => setDraft(event.target.value),
                }),
                h('div', { className: 'dtr-team-compose-row' },
                  h('button', {
                    className: 'dtr-team-btn dtr-primary', disabled: busy, onClick: () => send(nm),
                  }, busy ? '发送中…' : '发送'),
                  h('button', {
                    className: 'dtr-team-btn',
                    disabled: busy,
                    onClick: () => { setOpenFor(''); setDraft(''); setCardNote(null) },
                  }, '取消'),
                ),
              )
              : null,
          ),
          h('div', { className: 'dtr-team-actions' },
            h('button', {
              className: 'dtr-team-btn',
              disabled: !canOpen,
              title: canOpen ? `在会话里打开 ${nm.name}` : openReason,
              onClick: () => openSession(nm),
            }, '打开会话'),
            h('button', {
              className: 'dtr-team-btn',
              disabled: busy,
              onClick: () => {
                setCardNote(null)
                setDraft('')
                setOpenFor(isOpen ? '' : nm.name)
              },
            }, isOpen ? '收起' : nm.status === 'inactive' ? '发消息（会唤醒它）' : '发消息'),
            // 单卡停止：只有运行中的成员能停，其余置灰（不做无效果的点击）。
            h('button', {
              className: 'dtr-team-btn',
              disabled: busy || nm.status !== 'running',
              title: nm.status === 'running' ? `停止 ${nm.name} 当前这一轮` : '只有运行中的成员可以停止',
              onClick: () => stop(nm),
            }, '⏹ 停止'),
          ),
        )
      }

      const retry = () => setReloadSeq((n) => n + 1)
      let body
      if (!sessionId) {
        body = h('div', { className: 'dtr-team-empty' },
          h('div', null, '未识别当前会话'),
          h('button', { className: 'dtr-team-btn dtr-team-retry', onClick: retry }, '重试'),
        )
      } else if (state.status === 'error') {
        body = h('div', null,
          h('div', { className: 'dtr-team-error' }, `读取失败：${state.error}`),
          h('button', { className: 'dtr-team-btn dtr-team-retry', onClick: retry }, '重试'),
        )
      } else if (!data) {
        body = h('div', { className: 'dtr-team-empty' }, '正在读取团队成员…')
      } else if (members.length === 0) {
        body = h('div', { className: 'dtr-team-empty' }, '当前会话不属于任何团队，或团队里还没有成员。')
      } else {
        body = h('div', { className: 'dtr-team-list' }, roster.map(cardOf))
      }

      return h('div', { className: 'dtr-team-root' },
        h('style', null, TEAM_CSS),
        h('div', { className: 'dtr-team-head' },
          h('div', { className: 'dtr-team-heading' },
            h('h2', { className: 'dtr-team-title' }, '团队'),
            h('div', { className: 'dtr-team-summary', title: summaryTitle },
              summaryBase,
              summaryAlert ? h('span', { className: 'dtr-team-alert' }, ` · ${summaryAlert}`) : null,
            ),
          ),
          // 一键唤醒：汇总行右侧、刷新按钮左边。没有空闲成员时置灰。
          h('button', {
            className: 'dtr-team-wake',
            disabled: idleNames.length === 0 || wakeBusy,
            title: idleNames.length === 0 ? '没有空闲成员可唤醒' : `唤醒 ${idleNames.length} 个空闲成员`,
            onClick: () => wake(idleNames),
          }, wakeBusy ? '唤醒中…' : '唤醒空闲成员'),
          h('button', {
            className: 'dtr-team-refresh',
            disabled: !sessionId || state.status === 'loading',
            onClick: retry,
          }, state.status === 'loading' ? '刷新中…' : '刷新'),
        ),
        wakeNote,
        graph,
        body,
      )
    }

    return {
      inject: ['slots'],
      apply(ctx) {
        pluginCtx = ctx

        // 红线：房间控制条已经过用户实测，这一条目一个字都不改。
        ctx.slots.inject('conversation.input.dock', () => ctx.slots.register({
          name: 'conversation.input.dock',
          id: 'team-room-bar',
          order: 14,
          label: '团队房间',
        }, Bar))

        /**
         * 侧栏图标。注意 slots.inject 的第一个参数是**已声明的插槽全名**
         * （slots 源码注释：declared SlotMap key），不是 'sidebar' 这种组名——
         * 传组名会永远等不到声明，按钮就不会出现。
         * 注册这一个条目之后，侧栏自己负责生成按钮、解析标签、按同一 id 切主面板，
         * 这里不需要写任何切换逻辑。
         */
        ctx.slots.inject('sidebar.panellist', () => ctx.slots.register({
          name: 'sidebar.panellist',
          id: 'team',
          order: 20,
          label: '团队',
        }, TeamIcon))

        // 主面板：main 是 keyed 插槽，用 key 注册（不是 id），且与上面的 id 同名。
        ctx.slots.inject('main', () => ctx.slots.register({
          name: 'main',
          key: 'team',
        }, TeamBoard))
      },
    }
  },
})