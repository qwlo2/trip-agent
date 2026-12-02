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
    style = {};
    classList = {toggle() {}, remove() {}};
    append(...nodes) { this.children.push(...nodes); }
    replaceChildren(fragment) { this.children = fragment.children; }
    get firstChild() { return this.children[0]; }
    setAttribute() {}
}

function response(data, status = 200) {
    return {ok: status < 400, status, json: async () => structuredClone(data)};
}

const oldTurn = {turn: 1, user: "旧问题", assistant: "旧回答"};
const finalTurn = {turn: 5, user: "去哪里", assistant: "历史回答"};

async function page({turn = null, kind = "turn", history = [oldTurn]} = {}) {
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
    const ctx = vm.createContext({
        EventSource,
        document: {
            body: new Element(), addEventListener() {},
            getElementById: id => id === "streaming-answer" ? reply() : elements.get(id),
            createElement: () => new Element(), createDocumentFragment: () => new Element(),
            createTextNode: data => ({data, appendData(text) { this.data += text; }}),
        },
        addEventListener() {},
        localStorage: {getItem: () => "a", setItem() {}, removeItem() {}},
        fetch: async url => {
            if (routes.has(url)) return routes.get(url)();
            if (url === "/health") return response({status: "running"});
            if (url.startsWith("/sessions?")) return response([{session_id: "a", name: "旅行"}]);
            if (url.endsWith("/open")) return response(null, 204);
            if (url.endsWith("/messages")) return response({turns: model.history, incomplete_turn: null});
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
    return {ctx, elements, model, routes, streams, messages, reply, emit, step, delta,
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
    p.routes.set("/sessions/a/messages", () => new Promise(r => {resolveHistory = r;}));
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
    resolveHistory(response({turns: [oldTurn, finalTurn], incomplete_turn: null}));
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
        assert.equal(p.state.preview, null);
        assert.equal(p.messages().length, 2);
        if (status === "failed") {
            assert.equal(p.state.phase, "安全提示");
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
    p.routes.set("/sessions/a/messages", () => response({}, 500));
    p.emit("task/end", {...p.model.task, status: "completed", answer: "**最终回答**"});
    assert.equal(p.reply(), undefined);
    assert.equal(p.messages().at(-1).innerHTML, "<p><strong>最终回答</strong></p>\n");
    await settled();
    assert.equal(p.state.history.length, 0);
    assert.equal(p.state.retry, "load");
    p.routes.delete("/sessions/a/messages");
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
    const [answer, copy] = p.messages()[1].children;
    for (const part of ["<h1>杭州 🚀</h1>", "<strong>粗体</strong>", "<em>斜体</em>", "<s>删除</s>",
        "<ol>", "<li>西湖\n<ul>", "<blockquote>", "<hr>", "<table>", "<th>时间</th>", "<td>湖滨</td>",
        "<code>code</code>", '<pre><code class="language-js">  hello()</code></pre>']) {
        assert.ok(answer.innerHTML.includes(part), part);
    }
    let copied;
    p.ctx.navigator = {clipboard: {writeText: async text => { copied = text; }}};
    await copy.onclick();
    assert.equal(copied, source);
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
