"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const path = require("node:path");

const web = path.join(__dirname, "../web");
const html = fs.readFileSync(path.join(web, "index.html"), "utf8");
const scripts = [...html.matchAll(/<script src="\/static\/([^"]+)" defer>/g)]
    .map(match => fs.readFileSync(path.join(web, match[1]), "utf8"));
const settled = () => new Promise(resolve => setImmediate(resolve));

class Element {
    children = [];
    dataset = {};
    value = "";
    style = {setProperty(key, value) { this[key] = value; }};
    set textContent(value) { this.children = []; this.ownText = value; }
    get textContent() {
        return (this.ownText ?? "") + this.children.map(n => typeof n === "string" ? n : n.textContent ?? n.data ?? "").join("");
    }
    classes = new Set();
    classList = {toggle: (key, on) => on ? this.classes.add(key) : this.classes.delete(key),
        contains: key => this.classes.has(key), remove: key => this.classes.delete(key)};
    showModal() { this.open = true; }
    close() { this.open = false; }
    hidePopover() { this.onbeforetoggle({newState: "closed"}); }
    focus() {}
    select() {}
    get firstElementChild() { return this.children[0]; }
    getBoundingClientRect() { return {top: 0}; }
    prepend(fragment) { this.children.unshift(...fragment.children); }
    append(...nodes) { this.children.push(...nodes); }
    replaceChildren(fragment) {
        this.children = fragment.children;
        for (const node of this.children) node.parent = this;
    }
    before(node) {
        node.parent = this.parent;
        this.parent.children.splice(this.parent.children.indexOf(this), 0, node);
    }
    remove() { this.parent.children.splice(this.parent.children.indexOf(this), 1); }
    get lastElementChild() { return this.children.at(-1); }
    get firstChild() { return this.children[0]; }
    setAttribute(key, value) { this[key] = value; }
    hasAttribute(key) { return key in this; }
    removeAttribute(key) { delete this[key]; }
}

function response(data, status = 200) {
    return {ok: status < 400, status, json: async () => structuredClone(data)};
}

const oldTurn = {turn: 1, user: "旧问题", assistant: "旧回答"};
const finalTurn = {turn: 5, user: "去哪里", assistant: "历史回答"};

async function page({turn = null, kind = "turn", history = [oldTurn], storage = new Map([["trip-agent.lastSession", "a"]])} = {}) {
    const elements = new Map([...html.matchAll(/ id="([^"]+)"/g)].map(m => [m[1], new Element()]));
    const messages = () => elements.get("messages").children;
    const reply = () => messages().find(node => node.id === "streaming-answer");
    const model = {task: {task_id: "task", session_id: "a", kind, turn, question: "去哪里", status: "running"}, history};
    const routes = new Map();
    const streams = [];
    class EventSource {
        handlers = {};
        constructor(url) {
            assert.equal(url, "/tasks/task/events?after=0");
            assert.ok(streams.every(stream => stream.closed));
            streams.push(this);
        }
        addEventListener(type, fn) { this.handlers[type] = fn; }
        emit(type, data = {}) { this.handlers[type]({data: JSON.stringify(data)}); }
        close() { this.closed = true; }
    }
    const mediaQuery = () => ({matches: false, addEventListener(_, fn) { this.changed = fn; }});
    const systemTheme = mediaQuery();
    const windowEvents = new Map();
    for (const [tag, id] of html.matchAll(/<[^>]* id="([^"]+)"[^>]*>/g)) {
        const node = elements.get(id);
        for (const [, key, value] of tag.matchAll(/data-(i18n|label)="([^"]+)"/g)) node.dataset[key] = value;
        if (tag.includes(" title=")) node.title = "";
    }
    function* descendants(node) {
        yield node;
        for (const child of node.children ?? []) yield* descendants(child);
    }
    const ctx = vm.createContext({
        EventSource, matchMedia: query => query.includes("color-scheme") ? systemTheme : mediaQuery(),
        ResizeObserver: class { observe() {} },
        clearTimeout, setTimeout: fn => setTimeout(fn, 1800).unref(),
        document: {
            documentElement: new Element(),
            querySelector: () => elements.get("sessions").children
                .map(row => row.children[2]).find(actions => actions.children.length && actions.open),
            querySelectorAll: selector => [...elements.values()].flatMap(node => [...descendants(node)])
                .filter(node => node.dataset?.[selector.slice(6, -1)]),
            body: new Element(), addEventListener() {},
            getElementById: id => elements.get(id) ?? messages().find(node => node.id === id),
            createElement: () => new Element(), createDocumentFragment: () => new Element(),
            createElementNS: () => new Element(),
            createTextNode: data => ({data, appendData(text) { this.data += text; }}),
        },
        addEventListener: (name, handler) => windowEvents.set(name, handler),
        innerWidth: 1440, innerHeight: 900,
        localStorage: {getItem: key => storage.get(key) ?? null, setItem: (k, v) => storage.set(k, v), removeItem: k => storage.delete(k)},
        fetch: async (url, options) => {
            if (routes.has(url)) return routes.get(url)(options);
            if (url === "/health") return response({status: "running"});
            if (url.startsWith("/sessions?")) return response([{session_id: "a", name: "旅行"}]);
            if (url.endsWith("/documents")) return response([]);
            if (url.endsWith("/open")) return response(null, 204);
            const page = url.match(/^\/sessions\/[^/]+\/messages\?limit=20(?:&position=(\d+))?$/);
            if (page) {
                const end = Math.min(Number(page[1] ?? model.history.length), model.history.length);
                const start = Math.max(0, end - 20);
                return response({turns: model.history.slice(start, end), next_position: start || null, incomplete_turn: null});
            }
            if (url === "/tasks") return response([model.task]);
            if (url === "/tasks/task") return response(model.task);
            throw Error(url);
        },
    });
    ctx.window = ctx;
    for (const script of scripts) await vm.runInContext(script, ctx);
    const emit = (type, data) => streams.at(-1).emit(type, data);
    const step = (n, type = "llm/start") => {
        if (kind === "turn") model.task.turn = 5;
        emit(type, {turn: 5, step: n});
    };
    const delta = (text, n = 1) => emit("llm/content_delta", {turn: 5, step: n, delta: text});
    const think = (delta, step = 1) => emit("llm/reasoning_delta", {turn: 5, step, delta});
    const panel = () => messages().find(node => node.id === "streaming-reasoning");
    return {ctx, elements, model, routes, streams, systemTheme, storage, messages, reply, emit, step, delta, think, panel, windowEvents,
        text: () => reply()?.firstChild.data, state: vm.runInContext("state", ctx)};
}

test("只增量写入当前 Text，保留历史节点及阅读位置", async t => {
    const p = await page();
    const pane = p.elements.get("scroll");
    p.emit("task/queued"); p.emit("task/running");
    p.step(1, "step/start"); p.step(1);
    assert.equal(p.state.task.turn, 5);
    const [previous] = p.messages();
    const node = p.reply().firstChild;
    const renderMarkdown = t.mock.method(vm.runInContext("markdown", p.ctx), "render");
    Object.assign(pane, {scrollHeight: 500, scrollTop: 310, clientHeight: 150});
    p.delta('{"ans');
    assert.ok(p.reply().hidden);
    p.delta('wer":"杭州');
    assert.equal(p.text(), "杭州");
    assert.equal(pane.scrollTop, 500);
    pane.scrollTop = 12;
    p.delta("推荐<b>西湖</b>");
    p.delta('","used_session_ids":["来源"]}');
    assert.equal(p.text(), "杭州推荐<b>西湖</b>");
    assert.equal(pane.scrollTop, 12);
    assert.equal(p.reply().firstChild, node);
    assert.equal(p.messages()[0], previous);
    assert.equal(p.messages().length, 4);
    assert.equal(renderMarkdown.mock.callCount(), 0);
    p.ctx.render();
    assert.notEqual(p.reply().firstChild, node);
    assert.equal(p.reply().children.length, 1);
    assert.equal(p.text(), "杭州推荐<b>西湖</b>");
    p.emit("llm/end", {finish_reason: "stop"});
    p.emit("step/end");
    p.delta("忽略");
    assert.equal(p.text(), "杭州推荐<b>西湖</b>");
});

test("跨 Step 纯文本推理、折叠、缺口及重放", async () => {
    const p = await page();
    p.emit("stream/gap");
    p.think("忽略");
    p.step(1); p.think("");
    assert.equal(p.panel(), undefined);
    p.think("<b>甲</b>");
    const panel = p.panel(), node = panel.lastElementChild.firstChild;
    assert.equal(panel.open, true);
    assert.match(panel.firstChild.textContent, /部分思考内容缺失/);
    panel.open = false;
    panel.ontoggle();
    p.emit("llm/end", {finish_reason: "tool_calls"});
    p.think("迟到");
    p.emit("tool/start"); p.emit("tool/end");
    p.step(2, "step/start"); p.step(2);
    p.think("过期", 1); p.think("乙", 2); p.delta('{"answer":"正文', 2);
    assert.equal(p.panel(), panel);
    assert.equal(p.panel().lastElementChild.firstChild, node);
    assert.equal(node.data, "<b>甲</b>乙");
    assert.equal(panel.open, false);
    assert.equal(p.text(), "正文");
    p.ctx.render();
    assert.equal(p.panel().open, false);
    assert.equal(p.panel().lastElementChild.firstChild.data, node.data);
    p.emit("stream/gap"); p.think("忽略", 2);
    assert.equal(p.state.reasoning.text, node.data);
    const old = p.state.source;
    await p.ctx.refresh();
    assert.equal(p.panel(), undefined);
    p.step(1); p.think("重放");
    old.emit("llm/reasoning_delta", {turn: 5, step: 1, delta: "迟到"});
    p.emit("task/cancelling"); p.think("忽略");
    assert.equal(p.state.reasoning.text, "重放");
    p.emit("task/end", {...p.model.task, status: "completed", answer: "完成"});
    assert.equal(p.state.reasoning, null);
    assert.equal(p.panel(), undefined);
    await settled();
});

test("工具、格式纠正、事件缺口与 Step 归属", async () => {
    const p = await page();
    p.delta('{"answer":"忽略');
    assert.equal(p.text(), "");
    p.step(1); p.delta('{"answer":"工具草稿');
    p.emit("llm/end", {finish_reason: "tool_calls"});
    assert.ok(p.reply().hidden);
    p.step(2); p.delta('{"answer":"部分正文\\q', 2);
    assert.equal(p.text(), "部分正文");
    p.emit("llm/end", {finish_reason: "stop"});
    p.step(3, "step/start");
    assert.equal(p.text(), "");
    p.step(3); p.delta('{"answer":"旧片', 2); p.delta('{"answer":"正确', 3);
    assert.equal(p.text(), "正确");
    p.emit("stream/gap"); p.delta('{"answer":"残片', 3);
    assert.equal(p.text(), "");
    p.step(4); p.delta('{"answer":"新请求', 4);
    assert.equal(p.text(), "新请求");
});

test("断开、手动重连、刷新与切换会话", async () => {
    const p = await page();
    const replay = () => { p.step(1); p.delta('{"answer":"重放'); };
    replay();
    const old = p.streams[0];
    old.onerror();
    await settled();
    assert.equal(p.text(), "重放");
    await p.elements.get("retry").onclick();
    assert.equal(p.text(), "");
    replay();
    assert.equal(p.text(), "重放");
    await p.ctx.refresh();
    assert.equal(p.text(), "");
    replay();
    const last = p.streams.at(-1);
    await p.ctx.selectSession("b", "会话 B");
    last.emit("llm/content_delta", {turn: 5, step: 1, delta: "迟到"});
    assert.equal(p.state.preview, null);
    assert.equal(p.reply(), undefined);
    await p.ctx.selectSession("a", "会话 A");
    replay();
    assert.equal(p.text(), "重放");
});

test("从设置重新加载，健康检查失败时通过对话区重试", async () => {
    const p = await page();
    const dialog = p.elements.get("settings-dialog");
    const retry = p.elements.get("retry");
    let healthChecks = 0;
    p.routes.set("/health", () => {
        healthChecks++;
        return healthChecks === 1
            ? response({detail: "服务暂不接受新操作"}, 503)
            : response({status: "running"});
    });
    p.elements.get("settings").onclick();
    await p.elements.get("reload").onclick();
    assert.equal(dialog.open, false);
    assert.equal(p.elements.has("service"), false);
    assert.equal(p.elements.get("feedback").textContent, "服务暂不接受新操作");
    assert.equal(retry.hidden, false);
    await retry.onclick();
    assert.equal(healthChecks, 2);
    assert.equal(p.elements.get("feedback").textContent, "");
    assert.equal(retry.hidden, true);
});

test("取消失败可继续生成，服务器确认后等待真实终态", async () => {
    const p = await page();
    p.step(1); p.delta('{"answer":"正文');
    p.routes.set("/tasks/task/cancel", () => response({}, 500));
    await p.ctx.stop(); p.delta("继续");
    assert.equal(p.text(), "正文继续");
    p.emit("task/cancelling"); p.emit("task/running"); p.delta("忽略");
    assert.equal(p.state.task.status, "cancelling");
    assert.equal(p.text(), "正文继续");
    p.emit("stream/gap");
    assert.equal(p.text(), "");
    p.emit("task/end", {...p.model.task, turn: 5, status: "completed", answer: "**已提交**"});
    assert.equal(p.reply(), undefined);
    assert.equal(p.messages().at(-1).innerHTML, "<p><strong>已提交</strong></p>\n");
    await settled();
});

test("完成快照校正预览，等待历史期间迟到的查询不能重新激活任务", async () => {
    const p = await page();
    p.step(1); p.delta('{"answer":"草稿');
    let resolveHistory, resolveTask;
    p.routes.set("/sessions/a/messages?limit=20", () => new Promise(r => {resolveHistory = r;}));
    p.routes.set("/tasks/task", () => new Promise(r => {resolveTask = r;}));
    const pending = p.ctx.confirmTask(p.state.version, "task", true);
    p.emit("task/end", {...p.model.task, turn: 5, status: "completed", answer: "**完整回答**"});
    assert.equal(p.reply(), undefined);
    assert.equal(p.messages().at(-1).innerHTML, "<p><strong>完整回答</strong></p>\n");
    assert.equal(p.state.task, null);
    assert.equal(p.state.loading, true);
    assert.equal(p.elements.get("send").disabled, true);
    assert.equal(p.state.history.length, 1);
    resolveTask(response(p.model.task));
    await pending;
    assert.equal(p.state.task, null);
    assert.equal(p.streams.length, 1);
    resolveHistory(response({turns: [oldTurn, finalTurn], next_position: null, incomplete_turn: null}));
    await settled();
    assert.equal(p.reply(), undefined);
    assert.equal(p.messages().at(-1).firstChild.innerHTML, "<p>历史回答</p>\n");
});

test("已持久化的轮次及独立 Compact 不生成预览", async () => {
    for (const options of [{history: [finalTurn]}, {kind: "compact"}]) {
        const p = await page(options);
        p.step(1, "step/start"); p.step(1); p.delta('{"answer":"重复');
        assert.equal(p.reply(), undefined);
        assert.equal(p.state.preview, null);
        p.emit("task/end", {...p.model.task, turn: 5, status: "completed", answer: "重复"});
        assert.equal(p.reply(), undefined);
        await settled();
        assert.equal(p.messages().length, 2);
    }
});

for (const status of ["failed", "cancelled", "evicted"]) {
    test(status + " 清理未提交预览并重新读取历史", async () => {
        const p = await page();
        p.step(1); p.delta('{"answer":"未提交');
        p.think("部分");
        if (status === "evicted") {
            p.model.history = [finalTurn];
            p.routes.set("/tasks/task", () => response({}, 404));
            p.streams[0].onerror();
        } else {
            if (status === "failed") p.model.history = [{...finalTurn, assistant: null, status: "error"}];
            p.emit("task/end", {...p.model.task, status, error: status === "failed" ? "安全提示" : null});
        }
        await settled();
        assert.equal(p.reply(), undefined);
        assert.equal(p.state.task, null);
        assert.equal(p.state.reasoning, null);
        assert.equal(p.panel(), undefined);
        assert.equal(p.state.preview, null);
        assert.equal(p.messages().length, 2);
        if (status === "failed") {
            assert.equal(p.elements.get("feedback").textContent, "安全提示");
            assert.equal(p.messages().at(-1).textContent, "回答失败");
        }
        if (status === "evicted") assert.equal(p.messages().at(-1).firstChild.innerHTML, "<p>历史回答</p>\n");
    });
}

test("提交问题后开始流式展示，终态历史读取失败可重新加载", async () => {
    const p = await page();
    p.ctx.resetView(null, "新聊天");
    const question = p.elements.get("question");
    question.value = "去哪里";
    question.oninput();
    p.routes.set("/sessions", () => response({session_id: "a"}));
    p.routes.set("/sessions/a/tasks", () => response({task_id: "task", status: "queued"}));
    await p.elements.get("composer").onsubmit({preventDefault() {}});
    p.step(1);
    p.delta('{"answer":"杭州');
    assert.equal(p.text(), "杭州");
    p.ctx.render();
    const node = p.reply().firstChild;
    p.delta("西湖");
    assert.equal(node.data, "杭州西湖");
    p.routes.set("/sessions/a/messages?limit=20", () => response({}, 500));
    p.emit("task/end", {...p.model.task, status: "completed", answer: "**最终回答**"});
    assert.equal(p.reply(), undefined);
    assert.equal(p.messages().at(-1).innerHTML, "<p><strong>最终回答</strong></p>\n");
    await settled();
    assert.equal(p.state.history.length, 0);
    assert.equal(p.state.retry, "load");
    p.routes.delete("/sessions/a/messages?limit=20");
    p.model.task.status = "completed";
    p.model.history = [finalTurn];
    await p.ctx.refresh();
    assert.equal(p.messages().at(-1).firstChild.innerHTML, "<p>历史回答</p>\n");
    assert.equal(p.reply(), undefined);
});

test("历史回答使用实际 Markdown 发行库，复制保留原文", async () => {
    const source = ["# 杭州 🚀", "", "**粗体** *斜体* ~~删除~~", "", "1. 西湖", "   - 漫步",
        "", "> 引用", "", "---", "", "|时间|行程|", "|---|---|", "|早晨|湖滨|",
        "", "行内 `code`", "", "```js", "  hello()"].join("\n");
    const p = await page({history: [{...oldTurn, assistant: source}]});
    const [answer, copy, feedback] = p.messages()[1].children;
    for (const part of ["<h1>杭州 🚀</h1>", "<strong>粗体</strong>", "<em>斜体</em>", "<s>删除</s>",
        "<ol>", "<li>西湖\n<ul>", "<blockquote>", "<hr>", "<table>", "<th>时间</th>", "<td>湖滨</td>",
        "<code>code</code>", '<pre><code class="language-js">  hello()</code></pre>']) {
        assert.ok(answer.innerHTML.includes(part), part);
    }
    let copied;
    p.ctx.navigator = {clipboard: {writeText: async text => { copied = text; }}};
    await copy.onclick();
    assert.equal(copied, source);
    assert.equal(feedback.textContent, "已复制");
    assert.ok(copy.classList.contains("copied"));
    p.ctx.navigator = {};
    await copy.onclick();
    assert.match(feedback.textContent, /无法在此页面自动复制/);
    assert.equal(copy.classList.contains("copied"), false);
    p.ctx.navigator = {clipboard: {writeText: async () => { throw Error("denied"); }}};
    await copy.onclick();
    assert.match(feedback.textContent, /复制失败/);
    assert.equal(p.state.history[0].assistant, source);
});

test("完整回答转义原始标签并限制链接及图片", async () => {
    const p = await page();
    const tags = ['<script></script>', '<img src=x onerror="example">', '<iframe></iframe>',
        '<svg></svg>', '<b onclick="example">内容</b>'];
    for (const input of tags) {
        assert.equal(p.ctx.renderMarkdown(input).innerHTML,
            "<p>" + input.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;")
                .replaceAll('"', "&quot;") + "</p>\n");
    }
    const urls = ["javascript:example", "javascript&#58;example", "data:text/plain,example",
        "vbscript:example", "file:///tmp", "blob:example", "/sessions", "//example.org"];
    for (const url of urls) assert.doesNotMatch(p.ctx.renderMarkdown("[链接](" + url + ")").innerHTML, /<a\b/);
    for (const scheme of ["http", "https"]) {
        const url = scheme + "://example.org";
        assert.equal(p.ctx.renderMarkdown("[链接](" + url + ")").innerHTML,
            '<p><a href="' + url + '" target="_blank" rel="noopener noreferrer">链接</a></p>\n');
        assert.doesNotMatch(p.ctx.renderMarkdown(url).innerHTML, /<a\b/);
        assert.doesNotMatch(p.ctx.renderMarkdown("![图片](" + url + ")").innerHTML, /<img\b/);
    }
    assert.equal(p.ctx.renderMarkdown("```\n<iframe>\n```").innerHTML,
        "<pre><code>&lt;iframe&gt;\n</code></pre>\n");
});

function historyRows(count) {
    return Array.from({length: count}, (_, i) => ({turn: 10 + i * 3, user: "问题" + i, assistant: "**回答" + i + "**"}));
}

function holdOlder(p, position) {
    let resolve;
    const url = "/sessions/a/messages?limit=20&position=" + position;
    p.routes.set(url, () => new Promise(r => {resolve = r;}));
    const pending = p.elements.get("older").onclick();
    return {pending, url, release: data => resolve(data)};
}

test("旧页逐页前插，保留流式及历史节点，按响应时的阅读位置补偿", async t => {
    const history = historyRows(43);
    const p = await page({history});
    const older = p.elements.get("older");
    const nav = p.elements.get("history-nav");
    assert.equal(p.state.nextPosition, 23);
    assert.equal(p.state.history.length, 20);
    await older.onclick();
    assert.equal(p.state.nextPosition, 3);
    p.step(1); p.delta('{"answer":"流式');
    p.think("分页前");
    const reasoningNode = p.panel().lastElementChild.firstChild;
    const source = p.state.source, preview = p.state.preview, node = p.reply();
    const anchor = p.messages()[0], reply = p.messages()[1], pane = p.elements.get("scroll");
    anchor.getBoundingClientRect = () => ({
        top: p.messages().indexOf(anchor) * 30 + (nav.hidden ? 0 : 40) - pane.scrollTop,
    });
    const render = t.mock.method(vm.runInContext("markdown", p.ctx), "render");
    pane.scrollTop = 0;
    const req = holdOlder(p, 3);
    assert.ok(older.disabled);
    assert.match(older.textContent, /正在加载/);
    await older.onclick();
    pane.scrollTop = 12;
    const top = anchor.getBoundingClientRect().top;
    req.release(response({turns: history.slice(0, 3), next_position: null, incomplete_turn: 999}));
    await req.pending;
    assert.equal(anchor.getBoundingClientRect().top, top);
    assert.equal(pane.scrollTop, 152);
    assert.equal(render.mock.callCount(), 3);
    assert.equal(p.messages()[7], reply);
    assert.equal(p.reply(), node);
    p.think("后");
    assert.equal(p.panel().lastElementChild.firstChild, reasoningNode);
    assert.equal(reasoningNode.data, "分页前后");
    assert.equal(p.state.preview, preview);
    assert.equal(p.state.source, source);
    assert.equal(p.streams.length, 1);
    assert.equal(p.state.incomplete, null);
    assert.equal(p.text(), "流式");
    p.delta("继续");
    assert.equal(p.text(), "流式继续");
    assert.ok(nav.hidden);
    assert.deepEqual(Array.from(p.state.history, t => t.turn), history.map(t => t.turn));
});

for (const [kind, count, start] of [["重叠", 46, 5], ["相邻", 65, 5], ["缺口", 66, 46], ["缩短", 44, 24]]) {
    test("终态最新页合并：" + kind, async () => {
        const p = await page({history: historyRows(45)});
        await p.ctx.loadOlderHistory();
        assert.equal(p.state.nextPosition, 5);
        p.model.history = historyRows(count);
        p.model.history[count - 20].assistant = "更新";
        p.emit("task/end", {...p.model.task, status: "cancelled"});
        await settled();
        assert.deepEqual(Array.from(p.state.history, t => [t.turn, t.assistant]),
            p.model.history.slice(start).map(t => [t.turn, t.assistant]));
        assert.equal(p.state.nextPosition, start);
    });
}

for (const action of ["switch", "refresh", "finish"]) {
    test("过期旧页不能覆盖新请求：" + action, async () => {
        const p = await page({history: historyRows(25)});
        const stale = holdOlder(p, 5);
        if (action === "switch") await p.ctx.selectSession("b", "B");
        if (action === "refresh") await p.ctx.refresh();
        if (action === "finish") await p.ctx.finish(p.state.version, null);
        const nextUrl = "/sessions/" + p.state.sessionId + "/messages?limit=20&position=5";
        let resolve;
        p.routes.set(nextUrl, () => new Promise(r => {resolve = r;}));
        const pending = p.ctx.loadOlderHistory(), token = p.state.olderRequest;
        stale.release(action === "refresh" ? response({}, 500) :
            response({turns: historyRows(5), next_position: null, incomplete_turn: 100}));
        await stale.pending;
        assert.equal(p.state.olderRequest, token);
        assert.equal(p.state.history.length, 20);
        assert.equal(p.elements.get("older-feedback").textContent, "");
        resolve(response({turns: historyRows(5), next_position: null, incomplete_turn: null}));
        await pending;
        assert.equal(p.state.history.length, 25);
    });
}

test("旧页失败或不相邻时允许重试和发送；未知 POST 结果恢复时保留连续历史", async () => {
    const p = await page({history: historyRows(45)});
    p.model.task.status = "completed";
    await p.ctx.refresh();
    const url = "/sessions/a/messages?limit=20&position=25";
    for (const result of [response({}, 500), response({turns: historyRows(2), next_position: 2})]) {
        p.routes.set(url, () => result);
        const history = p.state.history;
        await p.ctx.loadOlderHistory();
        assert.equal(p.state.history, history);
        assert.equal(p.state.nextPosition, 25);
        assert.equal(p.elements.get("older").disabled, false);
        assert.ok(p.elements.get("older-feedback").textContent);
        assert.equal(p.state.retry, "");
    }
    p.routes.delete(url);
    await p.ctx.loadOlderHistory();
    const stale = holdOlder(p, 5);
    p.routes.set("/sessions/a/tasks", () => response({}, 500));
    p.elements.get("question").value = "再问";
    p.elements.get("question").oninput();
    assert.equal(p.elements.get("send").disabled, false);
    p.model.history = historyRows(46);
    await p.ctx.submit({preventDefault() {}});
    stale.release(response({}, 500));
    await stale.pending;
    assert.equal(p.state.nextPosition, 5);
    assert.equal(p.state.history.length, 41);
    assert.equal(p.elements.get("older-feedback").textContent, "");
});

function confirmDialog(p) {
    return p.elements.get("session-form").onsubmit({preventDefault() {}});
}

test("侧栏切换保留活动消息，输入法期间回车不提交", async () => {
    const p = await page(), source = p.state.source, reply = p.reply();
    const body = p.ctx.document.body;
    p.elements.get("close-sidebar").onclick();
    assert.ok(body.classList.contains("sidebar-collapsed"));
    p.ctx.navigation(false);
    assert.ok(body.classList.contains("sidebar-collapsed"));
    p.elements.get("menu").onclick();
    assert.equal(body.classList.contains("sidebar-collapsed"), false);
    vm.runInContext("mobile.matches = true", p.ctx);
    p.elements.get("menu").onclick();
    assert.ok(body.classList.contains("nav-open"));
    p.elements.get("shade").onclick();
    assert.equal(body.classList.contains("nav-open"), false);
    assert.equal(p.state.source, source);
    assert.equal(p.reply(), reply);
    let sends = 0;
    p.elements.get("composer").requestSubmit = () => sends++;
    for (const props of [{isComposing: true}, {keyCode: 229}, {shiftKey: true}, {}]) {
        p.elements.get("question").onkeydown({key: "Enter", preventDefault() {}, ...props});
    }
    assert.equal(sends, 1);
    p.step(1);
    assert.equal(p.elements.get("activity").textContent, "正在生成回答");
    assert.equal(p.elements.get("feedback").textContent, "");
    const input = p.elements.get("question");
    assert.ok(p.elements.get("welcome").hidden);
    p.ctx.resetView(null, "新聊天");
    assert.equal(p.elements.get("welcome").hidden, false);
    assert.equal(p.elements.get("question"), input);
});

test("侧栏拖拽在释放时保存宽度，保留流连接和活动消息", async () => {
    const p = await page();
    const sidebar = p.elements.get("sidebar"), handle = p.elements.get("sidebar-resize");
    const key = "trip-agent.sidebarWidth", width = "--desktop-sidebar-width";
    const source = p.state.source, reply = p.reply();
    const body = p.ctx.document.body;
    sidebar.getBoundingClientRect = () => ({width: Number.parseFloat(sidebar.style[width]) || 260});
    handle.setPointerCapture = id => { assert.equal(id, 1); };
    const pointer = {button: 0, pointerType: "mouse", pointerId: 1, clientX: 260, preventDefault() {}};
    handle.onpointerdown({...pointer, button: 2});
    assert.equal(body.classList.contains("sidebar-resizing"), false);
    handle.onpointerdown(pointer);
    handle.onpointermove({...pointer, clientX: 350});
    assert.equal(sidebar.style[width], "350px");
    assert.equal(body.classList.contains("sidebar-resizing"), true);
    assert.equal(p.storage.has(key), false);
    handle.onpointerup(pointer);
    handle.onlostpointercapture(pointer);
    assert.equal(body.classList.contains("sidebar-resizing"), false);
    assert.equal(p.storage.get(key), "350");
    assert.equal(p.state.source, source);
    assert.equal(p.reply(), reply);

    handle.onpointerdown({...pointer, clientX: 350});
    handle.onpointermove({...pointer, clientX: 400});
    handle.onlostpointercapture(pointer);
    assert.equal(sidebar.style[width], "350px");
    const restored = await page({storage: p.storage});
    assert.equal(restored.elements.get("sidebar").style[width], "350px");
});

test("会话菜单独立操作，重命名保留聊天节点与连接", async () => {
    const p = await page();
    p.state.sessions.push({session_id: "b", name: "B"});
    p.ctx.renderSessions();
    const rows = () => p.elements.get("sessions").children;
    let calls = 0;
    p.routes.set("/sessions/a/name", options => {
        calls++;
        assert.equal(options.method, "PATCH");
        assert.deepEqual(JSON.parse(options.body), {name: "杭州"});
        return response({name: "保存的名称", session_id: "a"});
    });
    const version = p.state.version, source = p.state.source, node = p.reply();
    p.step(1); p.think("改名前");
    const reasoning = p.panel();
    const [, toggle, actions] = rows()[0].children;
    assert.equal(toggle.popoverTargetElement, actions);
    assert.equal(actions.popover, "auto");
    assert.equal(p.state.version, version);
    const dialog = p.elements.get("session-dialog"), input = p.elements.get("session-name");
    for (const value of [null, "旅行"]) {
        actions.children[0].onclick();
        assert.equal(dialog.open, true);
        assert.equal(input.value, "旅行");
        if (value === null) p.elements.get("dialog-cancel").onclick();
        else { input.value = value; await confirmDialog(p); }
        assert.equal(dialog.open, false);
    }
    actions.children[0].onclick();
    input.value = " ";
    await confirmDialog(p);
    assert.equal(dialog.open, true);
    assert.equal(input["aria-invalid"], "true");
    assert.equal(p.elements.get("name-feedback").textContent, "请输入会话名称。");
    input.value = "旅行";
    input.oninput();
    assert.equal(p.elements.get("name-feedback").hidden, true);
    await confirmDialog(p);
    actions.children[1].onclick();
    assert.match(p.elements.get("dialog-description").textContent, /旅行.*不可撤销/);
    p.elements.get("dialog-cancel").onclick();
    assert.equal(calls, 0);
    assert.equal(p.state.sessionId, "a");
    actions.children[0].onclick();
    input.value = "  杭州 ";
    await confirmDialog(p);
    assert.equal(calls, 1);
    assert.equal(rows()[0].firstChild.textContent, "保存的名称");
    assert.equal(p.elements.get("title").textContent, "保存的名称");
    p.routes.set("/sessions/b/name", () => response({name: "新 B"}));
    rows()[1].children[2].firstChild.onclick();
    input.value = "新 B";
    await confirmDialog(p);
    p.think("后");
    assert.equal(p.panel(), reasoning);
    assert.equal(reasoning.lastElementChild.firstChild.data, "改名前后");
    assert.equal(p.state.title, "保存的名称");
    assert.equal(p.state.source, source);
    assert.equal(p.reply(), node);
    assert.equal(p.state.version, version);
});

test("确认弹窗时复查目录和会话身份，读取历史期间仍可切换", async () => {
    const p = await page();
    let requests = 0;
    p.routes.set("/sessions/a", () => { requests++; return response(null, 204); });
    p.ctx.openSessionDialog(p.state.sessions[0], "delete");
    p.state.loading = true;
    p.ctx.controls();
    assert.equal(p.elements.get("sessions").inert, false);
    await confirmDialog(p);
    p.state.loading = false;
    p.ctx.openSessionDialog(p.state.sessions[0], "delete");
    p.state.sessions = [];
    await confirmDialog(p);
    assert.equal(requests, 0);
    assert.equal(p.state.sessionAction, null);
});

test("删除其他会话重置目录游标，管理期间继续接收 SSE", async () => {
    const p = await page();
    const other = {session_id: "b", name: "B"};
    p.state.sessions.push(other);
    p.state.offset = 50;
    p.state.more = true;
    const node = p.reply(), source = p.state.source, history = p.state.history;
    p.step(1);
    let release, calls = 0;
    p.routes.set("/sessions/b", options => {
        assert.equal(options.method, "DELETE");
        calls++;
        return new Promise(r => {release = r;});
    });
    p.ctx.openSessionDialog(other, "delete");
    const pending = confirmDialog(p);
    await p.ctx.manageSession(other, "delete");
    await p.ctx.selectSession("b", "B");
    await p.ctx.refresh();
    assert.equal(calls, 1);
    for (const id of ["more", "new-chat", "reload", "send"]) assert.ok(p.elements.get(id).disabled);
    assert.equal(p.elements.get("stop").disabled, false);
    p.elements.get("question").value = "草稿";
    p.think("删除中");
    const reasoning = p.panel();
    p.delta('{"answer":"继续生成');
    release(response(null, 204));
    await pending;
    assert.equal(p.state.sessionId, "a");
    assert.equal(p.state.offset, 1);
    assert.equal(p.state.more, false);
    assert.equal(p.reply(), node);
    assert.equal(p.state.history, history);
    assert.equal(p.state.source, source);
    p.think("继续");
    assert.equal(p.panel(), reasoning);
    assert.equal(reasoning.lastElementChild.firstChild.data, "删除中继续");
    assert.equal(p.text(), "继续生成");
    assert.equal(p.elements.get("question").value, "草稿");
    assert.equal(p.state.sessionAction, null);
});

test("当前会话删除结果按 ID 确认，保留安全错误", async () => {
    for (const [status, lookup, removed] of [[204, 0, true], [404, 0, true], [409, 0, false],
        [500, 200, false], [500, 404, true], [500, 409, false]]) {
        const p = await page();
        const detail = status === 500 ? "清理失败" : "会话占用或不存在";
        let probes = 0, deletes = 0;
        p.routes.set("/sessions/a", () => { deletes++; return response({detail}, status); });
        p.routes.set("/sessions/a/messages?limit=1", () => { probes++; return response({}, lookup); });
        p.routes.set("/sessions?limit=25&offset=0", () => response([{session_id: "b", name: "B"}]));
        p.state.retry = "load";
        p.ctx.openSessionDialog(p.state.sessions[0], "delete");
        await confirmDialog(p);
        assert.equal(deletes, 1);
        assert.equal(probes, Number(status === 500));
        assert.equal(p.state.sessionId, removed ? null : "a");
        assert.equal(p.streams[0].closed === true, removed);
        assert.equal(p.state.sessionAction, null);
        assert.equal(p.elements.get("reload").disabled, false);
        if (removed) assert.equal(p.state.title, "新聊天");
        if (status !== 204) assert.ok(p.elements.get("session-feedback").textContent.includes(detail));
    }
});

test("删除确认后目录重载失败也不能恢复旧项", async () => {
    const p = await page();
    let stale;
    const url = "/sessions?limit=25&offset=0";
    p.routes.set(url, () => new Promise(r => {stale = r;}));
    const pending = p.ctx.loadSessions(true);
    p.routes.set(url, () => response([{session_id: "a", name: "旅行"}]));
    await p.ctx.loadSessions(true);
    p.routes.set(url, () => response({}, 500));
    p.routes.set("/sessions/a", () => response(null, 204));
    p.ctx.openSessionDialog(p.state.sessions[0], "delete");
    await confirmDialog(p);
    stale(response([{session_id: "a", name: "旅行"}]));
    await pending;
    assert.equal(p.state.sessions.length, 0);
    assert.equal(p.state.more, false);
    assert.ok(p.elements.get("session-feedback").textContent);
});

test("外观和语言即时更新，保留草稿、流式节点和用户内容", async () => {
    const p = await page();
    const root = p.ctx.document.documentElement;
    const choose = (id, value) => {
        const select = p.elements.get(id);
        select.value = value;
        select.onchange();
    };
    assert.equal(root.lang, "zh-CN");
    assert.equal(root.dataset.theme, "light");
    p.step(1); p.think("推理"); p.delta('{"answer":"正文');
    const panel = p.panel(), reply = p.reply(), source = p.state.source;
    panel.open = false; panel.ontoggle();
    p.elements.get("question").value = "草稿";
    p.elements.get("settings").onclick();
    choose("language", "en");
    choose("theme", "dark");
    assert.equal(root.dataset.theme, "dark");
    choose("theme", "system");
    assert.equal(root.dataset.theme, "light");
    p.systemTheme.matches = true; p.systemTheme.changed();
    assert.equal(root.dataset.theme, "dark");
    assert.equal(root.lang, "en");
    assert.equal(p.elements.get("settings-label").textContent, "Settings");
    assert.equal(p.elements.get("question").placeholder, "Ask a travel question");
    assert.equal(p.elements.get("stop")["aria-label"], "Stop generating");
    assert.equal(p.elements.get("activity").textContent, "Generating response");
    assert.equal(p.elements.get("reload-label").textContent, "Reload");
    assert.equal(p.elements.get("title").textContent, "旅行");
    assert.equal(p.elements.get("question").value, "草稿");
    assert.equal(p.panel(), panel);
    assert.equal(panel.open, false);
    assert.equal(panel.firstChild.textContent, "Thinking");
    assert.equal(p.state.source, source);
    p.think("继续"); p.delta("继续");
    assert.equal(p.reply(), reply);
    assert.equal(p.state.reasoning.text, "推理继续");
    assert.equal(p.text(), "正文继续");
    assert.equal(p.messages()[0].textContent, oldTurn.user);
    const restored = await page({storage: p.storage});
    assert.equal(restored.ctx.document.documentElement.lang, "en");
    assert.equal(restored.elements.get("theme").value, "system");
});

test("翻译保留 SVG，会话菜单在滚动、折叠及窗口变动时关闭", async () => {
    const p = await page();
    const [, toggle, actions] = p.elements.get("sessions").children[0].children;
    const rename = actions.firstChild;
    const icon = rename.firstChild;
    toggle.getBoundingClientRect = () => ({top: 80, bottom: 114, right: 240});
    for (const close of [
        p.elements.get("sidebar-scroll").onscroll,
        p.elements.get("close-sidebar").onclick,
        p.windowEvents.get("resize")
    ]) {
        actions.open = true;
        actions.onbeforetoggle({newState: "open"});
        assert.equal(toggle["aria-expanded"], "true");
        close();
        assert.equal(toggle["aria-expanded"], "false");
    }
    p.elements.get("language").value = "en";
    p.elements.get("language").onchange();
    assert.equal(rename.firstChild, icon);
    assert.equal(icon.firstChild.href, "#icon-rename");
    assert.equal(rename.lastElementChild.textContent, "Rename");
    assert.equal(toggle.title, "Actions for 旅行");
});

test("远离最新消息时显示返回按钮，点击保留当前消息与流连接", async () => {
    const p = await page();
    const pane = p.elements.get("scroll"), button = p.elements.get("bottom");
    const source = p.state.source, reply = p.reply();
    Object.assign(pane, {scrollHeight: 1200, scrollTop: 750, clientHeight: 400});
    pane.onscroll();
    assert.equal(button.hidden, true);
    pane.scrollTop = 500;
    pane.onscroll();
    assert.equal(button.hidden, false);
    button.onclick();
    assert.equal(pane.scrollTop, pane.scrollHeight);
    assert.equal(button.hidden, true);
    assert.equal(p.state.source, source);
    assert.equal(p.reply(), reply);
    assert.equal(p.streams.length, 1);
});

test("新聊天创建期间改变设置，任务沿用点击发送时的语言", async () => {
    const p = await page({storage: new Map([["trip-agent.preferences", "{invalid"]])});
    assert.equal(p.ctx.document.documentElement.lang, "zh-CN");
    const lang = p.elements.get("language");
    lang.value = "en"; lang.onchange();
    let create, submitted;
    p.routes.set("/sessions", () => new Promise(resolve => { create = resolve; }));
    p.routes.set("/sessions/a/tasks", options => {
        submitted = JSON.parse(options.body);
        return response({task_id: "task", status: "queued"});
    });
    const input = p.elements.get("question");
    input.value = "原文"; input.oninput();
    const pending = p.ctx.submit({preventDefault() {}});
    lang.value = "zh-CN"; lang.onchange();
    create(response({session_id: "a"}));
    await pending;
    assert.deepEqual(submitted, {question: "原文", language: "en"});
});

test("首次上传保留草稿，上传结果未知只复查列表", async () => {
    const p = await page({storage: new Map()});
    const input = p.elements.get("question");
    input.value = "我的草稿";
    const file = new Blob(["lake"]);
    file.name = "<lake>.md";
    p.ctx.Blob = Blob;
    for (const [bad, message] of [[{name:"x.pdf",size:1}, /仅支持/], [{name:"x.md",size:0}, /不能为空/], [{name:"x.txt",size:1048577}, /超过/]]) {
        await p.ctx.changeDocument(bad, null);
        assert.ok(!p.state.sessionId);
        assert.match(p.elements.get("document-status").textContent, message);
    }
    const doc = {document_id: "doc", filename: file.name, size_bytes: 4};
    let uploads = 0;
    p.routes.set("/sessions", options => {
        assert.deepEqual(JSON.parse(options.body), {name: file.name});
        return response({session_id:"a"});
    });
    p.routes.set("/sessions/a/documents?filename=%3Clake%3E.md", options => {
        assert.equal(options.body, file);
        assert.equal(options.headers["Content-Type"], "application/octet-stream");
        assert.ok(p.elements.get("send").disabled);
        uploads++;
        throw Error("lost response");
    });
    p.routes.set("/sessions/a/documents", () => response([doc]));
    await p.ctx.changeDocument(file, null);
    assert.equal(uploads, 1);
    assert.equal(input.value, "我的草稿");
    assert.equal(p.state.sessionId, "a");
    assert.equal(p.state.documents[0].filename, file.name);
    assert.match(p.elements.get("document-list").textContent, /<lake>.md/);
    assert.match(p.elements.get("document-status").textContent, /检查文件列表/);
    for (const [code, message] of [[201, /索引构建成功/], [200, /复用现有文档/]]) {
        p.routes.set("/sessions/a/documents?filename=%3Clake%3E.md", () => response(doc, code));
        await p.ctx.changeDocument(file, null);
        assert.match(p.elements.get("document-status").textContent, message);
        assert.equal(input.value, "我的草稿");
    }
    p.ctx.confirm = () => true;
    p.routes.set("/sessions/a/documents/doc", () => response({detail:"清理失败"}, 500));
    p.routes.set("/sessions/a/documents", () => response([]));
    await p.ctx.changeDocument(null, doc);
    assert.equal(p.state.documents.length, 0);
    assert.match(p.elements.get("document-status").textContent, /清理失败.*不存在/);
});

test("过期文档响应及文档读取错误不干扰 SSE", async () => {
    const p = await page();
    const source = p.state.source, node = p.reply();
    assert.equal(p.elements.get("upload").disabled, true);
    let release;
    p.routes.set("/sessions/a/documents", () => new Promise(resolve => {release = resolve;}));
    const old = p.ctx.loadDocuments();
    p.routes.set("/sessions/a/documents", () => response({detail:"无法读取"}, 500));
    await p.ctx.loadDocuments();
    release(response([{document_id:"old"}]));
    await old;
    assert.match(p.elements.get("document-list-error").textContent, /无法读取/);
    p.elements.get("document-status").textContent = "上传结果未确认";
    p.routes.set("/sessions/a/documents", () => response([]));
    await p.ctx.loadDocuments();
    assert.equal(p.elements.get("document-list-error").textContent, "");
    assert.equal(p.elements.get("document-status").textContent, "上传结果未确认");
    assert.equal(p.state.documents.length, 0);
    assert.equal(p.state.source, source);
    assert.equal(p.reply(), node);
});
