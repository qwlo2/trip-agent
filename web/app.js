"use strict";

const markdown = window.markdownit({html: false, linkify: false, typographer: false, breaks: false});
markdown.disable("image");
markdown.validateLink = url => /^https?:\/\//i.test(url);
markdown.renderer.rules.link_open = (tokens, index, options, env, renderer) => {
    tokens[index].attrSet("target", "_blank");
    tokens[index].attrSet("rel", "noopener noreferrer");
    return renderer.renderToken(tokens, index, options);
};

const $ = id => document.getElementById(id);
const HISTORY_PAGE_SIZE = 20;
const ACTIVE = new Set(["queued", "running", "cancelling"]);
const statusText = {queued: "等待执行", running: "正在处理", cancelling: "正在停止",
    completed: "正在读取最终历史", cancelled: "已停止", failed: "回答失败"};
const historyStatus = {cancelled: "已停止", error: "回答失败", max_steps: "已达到最大执行步数"};
const storageKey = "trip-agent.lastSession";
const state = {
    sessions: [], offset: 0, more: false, listVersion: 0, listBusy: false, sessionAction: null,
    sessionId: null, history: [], incomplete: null, task: null, source: null, preview: null, reasoning: null,
    nextPosition: null, olderRequest: null,
    version: 0, loading: false, submitting: false, stopping: false,
    phase: "", error: "", retry: "", title: "新聊天"
};
const sessionUrl = id => "/sessions/" + encodeURIComponent(id);
const taskUrl = id => "/tasks/" + encodeURIComponent(id);

async function request(path, body, method = "GET") {
    let response;
    try {
        response = await fetch(path, body === undefined ? {method} : {
            method, headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)
        });
    } catch {
        throw new Error("网络连接失败，请检查连接后重新加载。");
    }
    if (response.status === 204) return null;
    let data;
    try {
        data = await response.json();
    } catch {
        throw new Error("服务返回了无法读取的响应，请重新加载。");
    }
    if (!response.ok) {
        const error = new Error(typeof data?.detail === "string" ? data.detail : "服务请求失败");
        error.status = response.status;
        throw error;
    }
    return data;
}

function element(tag, className, text) {
    const node = document.createElement(tag);
    node.className = className;
    node.textContent = text;
    return node;
}

function navigation(show) {
    document.body.classList.toggle("nav-open", show);
    $("menu").setAttribute("aria-expanded", String(show));
}

function renderSessions() {
    const list = document.createDocumentFragment();
    for (const item of state.sessions) {
        const button = element("button", "", item.name);
        button.title = item.name;
        if (item.session_id === state.sessionId) button.setAttribute("aria-current", "page");
        button.onclick = () => selectSession(item.session_id, item.name);
        const row = element("div", "session-row", "");
        const toggle = element("button", "", "···");
        toggle.setAttribute("aria-label", item.name + "的操作");
        toggle.setAttribute("aria-expanded", "false");
        const actions = element("div", "session-actions", "");
        actions.popover = "auto";
        toggle.popoverTargetElement = actions;
        actions.onbeforetoggle = event => {
            const open = event.newState === "open";
            toggle.setAttribute("aria-expanded", String(open));
            if (open) {
                const rect = toggle.getBoundingClientRect();
                actions.style.left = Math.max(8, rect.right - 148) + "px";
                actions.style.top = rect.bottom + 96 <= window.innerHeight
                    ? rect.bottom + "px" : Math.max(8, rect.top - 96) + "px";
            }
        };
        const rename = element("button", "", "重命名");
        const remove = element("button", "delete", "删除");
        rename.onclick = () => { actions.hidePopover(); openSessionDialog(item, "rename"); };
        remove.onclick = () => { actions.hidePopover(); openSessionDialog(item, "delete"); };
        actions.append(rename, remove);
        row.append(button, toggle, actions);
        list.append(row);
    }
    $("sessions").replaceChildren(list);
    $("more").hidden = !state.more;
    controls();
}

function canManageSession() {
    return !(state.sessionAction || state.listBusy || state.loading || state.submitting);
}

function openSessionDialog(item, action) {
    if (!canManageSession()) return;
    const dialog = $("session-dialog"), input = $("session-name");
    const rename = action === "rename";
    $("dialog-title").textContent = rename ? "重命名聊天" : "删除聊天？";
    $("dialog-description").hidden = rename;
    $("dialog-description").textContent = rename ? "" : "将删除「" + item.name + "」及其聊天记录。此操作不可撤销。";
    input.hidden = !rename;
    input.value = item.name;
    $("dialog-confirm").textContent = rename ? "保存" : "删除";
    $("dialog-confirm").className = rename ? "" : "delete";
    $("session-form").onsubmit = event => {
        event.preventDefault();
        dialog.close();
        return manageSession(item, action, input.value.trim());
    };
    dialog.showModal();
    if (rename) input.select();
    else $("dialog-cancel").focus();
}

async function manageSession(item, action, name) {
    if (!canManageSession() || !state.sessions.includes(item)) return;
    const feedback = $("session-feedback");
    feedback.textContent = "";
    const id = item.session_id;
    if (action === "rename") {
        if (name === item.name) return;
        if (!name) {
            feedback.textContent = "请输入会话名称。";
            return;
        }
    }

    state.sessionAction = action;
    controls();
    try {
        if (action === "rename") {
            const saved = await request(sessionUrl(id) + "/name", {name}, "PATCH");
            item.name = saved.name;
            if (id === state.sessionId) $("title").textContent = state.title = saved.name;
            renderSessions();
        } else {
            await deleteSession(id, feedback);
        }
    } catch (error) {
        const message = error.status === 409
            ? error.message + "。请等待任务结束或先停止生成。" : error.message;
        feedback.textContent = [feedback.textContent, message].filter(Boolean).join(" ");
    } finally {
        state.sessionAction = null;
        controls();
    }
}

async function deleteSession(id, feedback) {
    let removed = true;
    try {
        await request(sessionUrl(id), undefined, "DELETE");
    } catch (error) {
        if (error.status && error.status < 500 && error.status !== 404) throw error;
        feedback.textContent = error.message;
        if (error.status !== 404) {
            // 目录第一页可能没有该 ID，按 ID 只读复查，不增加打开次数。
            removed = false;
            try {
                await request(sessionUrl(id) + "/messages?limit=1");
            } catch (check) {
                removed = check.status === 404;
            }
        }
    }
    if (removed) {
        state.sessions = state.sessions.filter(s => s.session_id !== id);
        state.more = false;
        state.offset = 0;
        if (id === state.sessionId) resetView(null, "新聊天");
        else renderSessions();
    }
    await loadSessions(true);
}

async function loadSessions(reset) {
    const token = ++state.listVersion;
    const offset = reset ? 0 : state.offset;
    state.listBusy = true;
    controls();
    try {
        const rows = await request("/sessions?limit=25&offset=" + offset);
        if (token !== state.listVersion) return;
        const items = new Map((reset ? [] : state.sessions).map(s => [s.session_id, s]));
        for (const row of rows) items.set(row.session_id, row);
        state.sessions = [...items.values()];
        state.offset = offset + rows.length;
        state.more = rows.length === 25;
    } finally {
        if (token === state.listVersion) {
            state.listBusy = false;
            renderSessions();
        }
    }
}

function resizeInput() {
    const input = $("question");
    input.style.height = "auto";
    input.style.height = Math.min(input.scrollHeight, 170) + "px";
}

function controls() {
    const task = state.task;
    const managing = state.sessionAction !== null;
    $("welcome").hidden = Boolean(state.history.length || task || state.incomplete !== null ||
        state.loading || state.submitting || state.error || state.phase);
    $("sessions").inert = managing || state.submitting;
    $("more").disabled = managing || state.listBusy || state.submitting || state.loading;
    $("history-nav").hidden = state.nextPosition === null;
    $("older").disabled = !!state.olderRequest || state.loading || state.submitting;
    $("older").textContent = state.olderRequest ? "正在加载…" : "加载更早的消息";
    const orphan = state.incomplete !== null && !(task?.kind === "turn" && task.turn === state.incomplete);
    const activity = $("activity");
    const phase = task?.kind === "turn" ? state.phase : "";
    activity.hidden = !phase;
    if (activity.textContent !== phase) activity.textContent = phase;
    const notes = [state.error, phase ? "" : state.phase, orphan ? "历史中有未闭合的轮次 " + state.incomplete : ""];
    const text = notes.filter(Boolean).join("\n");
    if ($("feedback").textContent !== text) $("feedback").textContent = text;
    $("feedback").classList.toggle("error", Boolean(state.error));
    $("retry").hidden = !state.retry;
    $("retry").textContent = state.retry === "connect" ? "重新连接" : "重新加载";
    $("retry").disabled = managing || state.loading || state.submitting;
    $("send").hidden = Boolean(task);
    $("send").disabled = !($("question").value.trim()) || Boolean(task) ||
        managing || state.loading || state.submitting || state.retry === "load" || orphan;
    $("question").readOnly = state.submitting;
    $("stop").hidden = !task;
    $("stop").disabled = !task || state.loading || state.stopping || task.status === "cancelling";
    $("new-chat").disabled = managing || state.submitting;
    $("reload").disabled = managing || state.submitting || state.loading;
}

function nearBottom(pane) {
    return pane.scrollHeight - pane.scrollTop - pane.clientHeight < 80;
}

function renderMarkdown(text) {
    const node = document.createElement("div");
    node.className = "answer markdown";
    node.innerHTML = markdown.render(text);
    return node;
}

function renderTurn(list, turn) {
    const user = element("div", "user", turn.user);
    user.dataset.turn = turn.turn;
    list.append(user);
    if (turn.assistant !== null) {
        const reply = document.createElement("div");
        const copy = element("button", "copy quiet", "复制回答");
        copy.onclick = async () => {
            try {
                await navigator.clipboard.writeText(turn.assistant);
                copy.textContent = "已复制";
            } catch {
                copy.textContent = "复制失败，请选择文本复制";
            }
        };
        reply.append(renderMarkdown(turn.assistant), copy);
        list.append(reply);
    } else {
        list.append(element("div", "outcome", historyStatus[turn.status]));
    }
}

function reasoningPanel(reasoning) {
    const panel = document.createElement("details");
    panel.id = "streaming-reasoning";
    panel.open = reasoning.expanded;
    panel.ontoggle = () => {
        if (panel === $("streaming-reasoning")) reasoning.expanded = panel.open;
    };
    const summary = element("summary", "", reasoning.incomplete ? "思考过程（部分思考内容缺失）" : "思考过程");
    const body = document.createElement("div");
    body.className = "reasoning-text";
    body.append(document.createTextNode(reasoning.text));
    panel.append(summary, body);
    return panel;
}

function render(scroll = "near", task = state.task) {
    const pane = $("scroll");
    const near = nearBottom(pane);
    const list = document.createDocumentFragment();
    for (const turn of state.history) renderTurn(list, turn);
    if (task?.kind === "turn" && !state.history.some(t => t.turn === task.turn)) {
        const temp = element("div", "user", task.question);
        temp.dataset.taskId = task.task_id;
        list.append(temp);
        if (task.status === "completed") {
            list.append(renderMarkdown(task.answer));
        } else {
            if (state.reasoning?.text && state.reasoning.turn === task.turn) {
                list.append(reasoningPanel(state.reasoning));
            }
            const text = state.preview?.turn === task.turn ? state.preview.text : "";
            const reply = document.createElement("div");
            reply.id = "streaming-answer";
            reply.className = "answer";
            reply.append(document.createTextNode(text));
            reply.hidden = !text;
            list.append(reply);
        }
    }
    $("messages").replaceChildren(list);
    $("title").textContent = state.title;
    controls();
    if (scroll === "bottom" || (scroll === "near" && near)) pane.scrollTop = pane.scrollHeight;
}

function closeStream() {
    state.source?.close();
    state.source = null;
}

function clearPreview() {
    state.preview = null;
    const reply = $("streaming-answer");
    if (reply) {
        reply.firstChild.data = "";
        reply.hidden = true;
    }
}

function clearTurnPreview() {
    clearPreview();
    state.reasoning = null;
    $("streaming-reasoning")?.remove();
}

function resetView(id, title) {
    closeStream();
    clearTurnPreview();
    state.version++;
    invalidateOlderRequest();
    state.nextPosition = null;
    Object.assign(state, {sessionId: id, title, history: [], incomplete: null, task: null,
        submitting: false, stopping: false, loading: Boolean(id), phase: "", error: "", retry: ""});
    if (id) localStorage.setItem(storageKey, id);
    else localStorage.removeItem(storageKey);
    $("question").value = "";
    resizeInput();
    navigation(false);
    renderSessions();
    render();
    return state.version;
}

function problem(error, retry = "load") {
    state.error = error.message;
    state.retry = retry;
    controls();
}

function invalidateOlderRequest() {
    state.olderRequest = null;
    $("older-feedback").textContent = "";
}

function historyUrl() {
    return sessionUrl(state.sessionId) + "/messages?limit=" + HISTORY_PAGE_SIZE;
}

async function loadHistory(v, merge = false) {
    const result = await request(historyUrl());
    if (v !== state.version) return;
    const oldStart = state.nextPosition ?? 0;
    const oldEnd = oldStart + state.history.length;
    const newStart = result.next_position ?? 0;
    const newEnd = newStart + result.turns.length;
    // 仅保留最新页之前、与其连续且仍然有效的前缀。
    if (merge && state.history.length && oldStart < newStart && newStart <= oldEnd && oldEnd <= newEnd) {
        state.history = state.history.slice(0, newStart - oldStart).concat(result.turns);
    } else {
        state.history = result.turns;
        state.nextPosition = result.next_position;
    }
    state.incomplete = result.incomplete_turn;
}

async function loadOlderHistory() {
    const position = state.nextPosition;
    if (!state.sessionId || position === null || state.olderRequest || state.loading || state.submitting) return;
    const v = state.version;
    const token = {};
    state.olderRequest = token;
    const current = () => v === state.version && state.olderRequest === token;
    const feedback = $("older-feedback");
    feedback.textContent = "";
    controls();
    let anchor, previousTop;
    try {
        const result = await request(historyUrl() + "&position=" + position);
        if (!current()) return;
        if (!result.turns.length || (result.next_position ?? 0) + result.turns.length !== position) {
            feedback.textContent = "历史分页已变化，请重新加载。";
            return;
        }
        const fragment = document.createDocumentFragment();
        for (const turn of result.turns) renderTurn(fragment, turn);
        const messages = $("messages");
        anchor = messages.firstElementChild;
        previousTop = anchor.getBoundingClientRect().top;
        messages.prepend(fragment);
        state.history = result.turns.concat(state.history);
        state.nextPosition = result.next_position;
    } catch (error) {
        if (current()) feedback.textContent = error.message;
    } finally {
        if (current()) {
            state.olderRequest = null;
            controls();
            if (anchor) $("scroll").scrollTop += anchor.getBoundingClientRect().top - previousTop;
        }
    }
}

function phaseFor(task) {
    const prefix = task.kind === "compact" ? "会话压缩 · " : "";
    return prefix + statusText[task.status];
}

async function finish(v, snapshot) {
    invalidateOlderRequest();
    closeStream();
    clearTurnPreview();
    state.task = null;
    state.loading = true;
    state.stopping = false;
    state.phase = snapshot ? (snapshot.error || statusText[snapshot.status]) : "正在读取历史";
    state.error = state.retry = "";
    render("near", snapshot?.status === "completed" ? snapshot : null);
    try {
        await loadHistory(v, true);
        if (v !== state.version) return;
        if (!snapshot || snapshot.status === "completed") state.phase = "";
    } catch (error) {
        if (v === state.version) problem(error);
    } finally {
        if (v === state.version) {
            state.loading = false;
            render();
        }
    }
}

async function confirmTask(v, id, subscribe) {
    let snapshot;
    try {
        snapshot = await request(taskUrl(id));
    } catch (error) {
        if (v !== state.version || state.task?.task_id !== id) return;
        if (error.status === 404) return finish(v, null);
        problem(error, "connect");
        return;
    }
    if (v !== state.version || state.task?.task_id !== id) return;
    if (!ACTIVE.has(snapshot.status)) return finish(v, snapshot);
    state.task = snapshot;
    state.phase = phaseFor(snapshot);
    state.retry = subscribe ? "" : "connect";
    state.error = subscribe ? "" : "实时连接已断开。";
    render();
    if (subscribe) watch(v, id);
}

function watch(v, id) {
    closeStream();
    clearTurnPreview();
    let parser = null;
    const source = new EventSource(taskUrl(id) + "/events?after=0");
    state.source = source;
    const current = () => v === state.version && state.source === source && state.task?.task_id === id;
    const phases = {"step/start": "正在处理", "llm/start": "正在生成回答",
        "llm/end": "正在处理", "tool/start": "正在调用工具", "tool/end": "正在处理", "step/end": "正在处理"};
    for (const type of ["task/queued", "task/running", "task/cancelling", ...Object.keys(phases), "stream/gap"]) {
        source.addEventListener(type, event => {
            if (!current()) return;
            if (type === "stream/gap") {
                parser = null;
                clearPreview();
                if (state.task.kind === "turn") {
                    state.reasoning ??= {turn: state.task.turn, text: "", expanded: true};
                    state.reasoning.incomplete = true;
                    const panel = $("streaming-reasoning");
                    if (panel) panel.firstChild.textContent = "思考过程（部分思考内容缺失）";
                }
            }
            if (state.task.status === "cancelling") return;
            if (type === "step/start" || type === "llm/start") {
                const {turn, step} = JSON.parse(event.data);
                parser = null;
                clearPreview();
                if (state.task.kind === "turn" && state.task.turn === null) {
                    state.task.turn = turn;
                    if (state.history.some(t => t.turn === turn)) render();
                }
                if (type === "llm/start" && state.task.turn === turn && $("streaming-answer")) {
                    parser = new AnswerStreamParser();
                    state.preview = {turn, step, text: ""};
                }
            } else if (type === "llm/end") {
                parser = null;
                if (JSON.parse(event.data).finish_reason === "tool_calls") clearPreview();
            }
            if (type === "task/cancelling") state.task.status = "cancelling";
            if (type === "task/running") state.task.status = "running";
            state.phase = phases[type] || phaseFor(state.task);
            controls();
        });
    }
    source.addEventListener("llm/reasoning_delta", event => {
        if (!current() || !parser || state.task.status === "cancelling") return;
        const {turn, step, delta} = JSON.parse(event.data);
        if (!delta || turn !== state.preview.turn || step !== state.preview.step) return;
        const pane = $("scroll");
        const near = nearBottom(pane);
        const reasoning = state.reasoning ??= {turn, text: "", expanded: true, incomplete: false};
        reasoning.turn ??= turn; // 重放开头的缺口可能早于首次获知轮次。
        let panel = $("streaming-reasoning");
        if (!panel) {
            panel = reasoningPanel(reasoning);
            $("streaming-answer").before(panel);
        }
        reasoning.text += delta;
        panel.lastElementChild.firstChild.appendData(delta);
        if (near) pane.scrollTop = pane.scrollHeight;
    });
    source.addEventListener("llm/content_delta", event => {
        if (!current() || !parser || state.task.status === "cancelling") return;
        const {turn, step, delta} = JSON.parse(event.data);
        if (turn !== state.preview.turn || step !== state.preview.step) return;
        const text = parser.feed(delta);
        if (!text) return;
        state.preview.text += text;
        const pane = $("scroll");
        const near = nearBottom(pane);
        const reply = $("streaming-answer");
        reply.hidden = false;
        reply.firstChild.appendData(text);
        if (near) pane.scrollTop = pane.scrollHeight;
    });
    source.addEventListener("task/end", event => {
        if (current()) finish(v, JSON.parse(event.data));
    });
    source.onerror = () => {
        if (!current()) return;
        closeStream();
        confirmTask(v, id, false);
    };
}

async function recover(v, scroll, merge = false) {
    invalidateOlderRequest();
    const tasks = await request("/tasks");
    if (v !== state.version) return;
    const found = tasks.find(t => t.session_id === state.sessionId && ACTIVE.has(t.status));
    await loadHistory(v, merge);
    if (v !== state.version) return;
    state.task = found || null;
    state.error = state.retry = state.phase = "";
    if (found) await confirmTask(v, found.task_id, true);
    if (v === state.version) render(scroll);
}

async function selectSession(id, title) {
    if (state.sessionAction || state.submitting) return;
    const v = resetView(id, title);
    try {
        await request(sessionUrl(id) + "/open", undefined, "POST");
        if (v === state.version) await recover(v, "bottom");
    } catch (error) {
        if (v !== state.version) return;
        if (error.status === 404) {
            resetView(null, "新聊天");
            return;
        }
        problem(error);
    } finally {
        if (v === state.version) {
            state.loading = false;
            render();
        }
    }
}

async function refresh() {
    if (state.sessionAction || state.submitting || state.loading) return;
    $("session-feedback").textContent = "";
    const v = ++state.version;
    invalidateOlderRequest();
    closeStream();
    clearTurnPreview();
    state.stopping = false;
    state.loading = true;
    state.error = state.phase = state.retry = "";
    controls();
    try {
        const health = await request("/health");
        if (v !== state.version) return;
        $("service").textContent = health.status === "running" ? "服务已连接" : "服务未就绪";
        $("service").classList.toggle("online", health.status === "running");
        await loadSessions(true);
        if (v !== state.version) return;
        if (state.sessionId) {
            await recover(v, "near");
        } else {
            const saved = localStorage.getItem(storageKey);
            if (saved) {
                const item = state.sessions.find(s => s.session_id === saved);
                await selectSession(saved, item?.name || "旅行会话");
            }
        }
    } catch (error) {
        if (v !== state.version) return;
        $("service").textContent = "连接异常";
        $("service").classList.remove("online");
        if (error.status === 404 && state.sessionId) resetView(null, "新聊天");
        else problem(error);
    } finally {
        if (v === state.version) {
            state.loading = false;
            render();
        }
    }
}

async function submit(event) {
    event.preventDefault();
    if ($("send").disabled) return;
    const v = state.version;
    const question = $("question").value;
    state.submitting = true;
    state.error = state.phase = state.retry = "";
    controls();
    try {
        if (!state.sessionId) {
            const name = Array.from(question.trim().replace(/[\r\n]+/g, " ")).slice(0, 30).join("");
            const {session_id: id} = await request("/sessions", {name}, "POST");
            if (v !== state.version) return;
            state.sessionId = id;
            state.title = name;
            localStorage.setItem(storageKey, id);
            await loadSessions(true);
        }
        const accepted = await request(sessionUrl(state.sessionId) + "/tasks", {question}, "POST");
        if (v !== state.version) return;
        state.task = {...accepted, session_id: state.sessionId, question, turn: null, kind: "turn"};
        state.phase = phaseFor(state.task);
        $("question").value = "";
        resizeInput();
        render("bottom");
        state.submitting = false;
        await confirmTask(v, accepted.task_id, true);
    } catch (error) {
        if (v !== state.version) return;
        // POST 结果可能未知。只重查目录、任务和历史，保留草稿供用户决定。
        try {
            if (state.sessionId) await recover(v, "near", true);
            else await loadSessions(true);
            if (v === state.version) state.error = error.message;
        } catch (readError) {
            if (v === state.version) problem(readError);
        }
    } finally {
        if (v === state.version) {
            state.submitting = false;
            render();
        }
    }
}

async function stop() {
    const task = state.task;
    if (!task || $("stop").disabled) return;
    const v = state.version;
    state.stopping = true;
    controls();
    try {
        const result = await request(taskUrl(task.task_id) + "/cancel", undefined, "POST");
        if (v !== state.version || state.task?.task_id !== task.task_id) return;
        if (!ACTIVE.has(result.status)) return await confirmTask(v, task.task_id, false);
        state.task.status = result.status;
        state.phase = phaseFor(state.task);
    } catch (error) {
        if (v !== state.version || state.task?.task_id !== task.task_id) return;
        if (error.status === 404) return await finish(v, null);
        problem(error);
    } finally {
        if (v === state.version && state.task?.task_id === task.task_id) {
            state.stopping = false;
            controls();
        }
    }
}

$("composer").onsubmit = submit;
$("question").oninput = () => { resizeInput(); controls(); };
$("question").onkeydown = event => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
        event.preventDefault();
        if (!event.repeat) $("composer").requestSubmit();
    }
};
$("new-chat").onclick = () => { resetView(null, "新聊天"); $("question").focus(); };
$("ideas").onclick = event => {
    const idea = event.target.closest("[data-prompt]");
    if (idea && !state.submitting) {
        $("question").value = idea.dataset.prompt;
        resizeInput();
        controls();
        $("question").focus();
    }
};
$("more").onclick = async () => {
    const v = state.version;
    try { await loadSessions(false); }
    catch (error) { if (v === state.version) problem(error); }
};
$("older").onclick = loadOlderHistory;
$("reload").onclick = refresh;
$("retry").onclick = async () => {
    if (state.retry !== "connect" || !state.task) return refresh();
    const v = state.version;
    state.loading = true;
    controls();
    try { await confirmTask(v, state.task.task_id, true); }
    finally { if (v === state.version) { state.loading = false; controls(); } }
};
$("stop").onclick = stop;
const mobile = window.matchMedia("(max-width: 720px)");
function toggleSidebar(show) {
    if (mobile.matches) navigation(show);
    else document.body.classList.toggle("sidebar-collapsed", !show);
    $(show ? "close-sidebar" : "menu").focus();
}
$("menu").onclick = () => toggleSidebar(true);
$("close-sidebar").onclick = () => toggleSidebar(false);
$("dialog-cancel").onclick = () => $("session-dialog").close();
$("shade").onclick = () => navigation(false);
document.addEventListener("keydown", event => { if (event.key === "Escape" && !$("session-dialog").open && !document.querySelector(":popover-open")) navigation(false); });
window.addEventListener("pagehide", closeStream);
window.addEventListener("pageshow", event => {
    if (!event.persisted) return;
    if (state.loading || state.submitting || state.sessionAction) {
        window.location.reload();
        return;
    }
    refresh();
});

refresh();
