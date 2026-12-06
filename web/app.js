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
const translations = {
    documents: ["会话文件", "Chat files"],
    upload: ["上传文件", "Upload file"],
    invalidFormat: ["仅支持 TXT 或 Markdown 文件。", "Choose a TXT or Markdown file."],
    emptyFile: ["文件不能为空。", "The file is empty."],
    largeFile: ["文件超过 1 MiB。", "The file exceeds 1 MiB."],
    reusedFile: ["文件已存在，已复用现有文档", "File already exists. Using the existing document."],
    indexedFile: ["文件上传及索引构建成功", "File uploaded and indexed."],
    indexing: ["正在上传并建立索引", "Uploading and indexing file"],
    absentFile: ["列表已确认该文件不存在。", "The file is no longer in the list."],
    presentFile: ["列表中仍有该文件。", "The file is still in the list."],
    checkFiles: ["上传结果未确认，请检查文件列表。", "Upload unconfirmed. Check the file list."],
    documentPrivacy: ["原文和查询将发送至 Embedding 服务，检索片段可能发送给聊天模型。", "Document text and queries go to the embedding service. Retrieved text may go to the chat model."],
    removeFile: ["删除文件及索引？聊天历史和长期记忆中的内容仍会保留。", "Delete the file and index? Chat history and long-term memory will retain existing content."],
    settings: ["设置", "Settings"],
    closeSettings: ["关闭设置", "Close settings"],
    appearance: ["外观", "Appearance"],
    theme: ["主题", "Theme"],
    light: ["浅色", "Light"],
    dark: ["深色", "Dark"],
    system: ["跟随系统", "System"],
    language: ["语言", "Language"],
    page: ["Trip Agent · 旅行对话", "Trip Agent · Travel chat"],
    newChat: ["新建聊天", "New chat"],
    untitled: ["新聊天", "New chat"],
    history: ["历史对话", "Chat history"],
    more: ["加载更多", "Load more"],
    reload: ["重新加载", "Reload"],
    welcome: ["这次，想去哪里？", "Where would you like to go?"],
    plan: ["规划行程", "Plan a trip"],
    discover: ["寻找目的地", "Find a destination"],
    prepare: ["出行准备", "Prepare for a trip"],
    planPrompt: ["帮我规划杭州三日游。", "Plan a three-day trip to Hangzhou."],
    discoverPrompt: ["我想周末出发，有哪些目的地值得一去？", "Where should I go for a weekend trip?"],
    preparePrompt: ["旅行前有哪些行李和交通事项需要准备？", "What should I pack and arrange for transport before my trip?"],
    older: ["加载更早的消息", "Load earlier messages"],
    hint: ["Enter 发送 · Shift + Enter 换行", "Enter to send · Shift + Enter for a new line"],
    verifyTravel: ["请在出行前核实重要旅行信息。", "Verify important travel information before you go."],
    bottom: ["返回底部", "Back to latest message"],
    closeDialog: ["关闭弹窗", "Close dialog"],
    cancel: ["取消", "Cancel"],
    sidebar: ["聊天侧边栏", "Chat sidebar"],
    collapse: ["收起侧边栏", "Collapse sidebar"],
    closeSidebar: ["关闭侧边栏", "Close sidebar"],
    openSidebar: ["打开会话列表", "Open chat list"],
    messages: ["聊天记录", "Messages"],
    question: ["旅行问题", "Travel question"],
    placeholder: ["输入你的旅行问题", "Ask a travel question"],
    send: ["发送问题", "Send question"],
    stop: ["停止生成", "Stop generating"],
    chatName: ["聊天名称", "Chat name"],
    queued: ["等待执行", "Queued"],
    running: ["正在处理", "Processing"],
    cancelling: ["正在停止", "Stopping"],
    completed: ["正在读取最终历史", "Loading final messages"],
    cancelled: ["已停止", "Stopped"],
    failed: ["回答失败", "Response failed"],
    max_steps: ["已达到最大执行步数", "Step limit reached"],
    generating: ["正在生成回答", "Generating response"],
    tool: ["正在调用工具", "Using a tool"],
    reading: ["正在读取历史", "Loading history"],
    compacting: ["会话压缩 · ", "Compacting chat · "],
    network: ["网络连接失败，请检查连接后重新加载。", "Network connection failed. Check your connection and reload."],
    unreadable: ["服务返回了无法读取的响应，请重新加载。", "The response could not be read. Please reload."],
    requestFailed: ["服务请求失败", "Request failed"],
    actions: ["{}的操作", "Actions for {}"],
    rename: ["重命名", "Rename"],
    delete: ["删除", "Delete"],
    renameChat: ["重命名聊天", "Rename chat"],
    deleteChat: ["删除聊天？", "Delete chat?"],
    deleteNotice: ["将删除「{}」及其聊天记录。此操作不可撤销。", "“{}” and its chat history will be deleted. This cannot be undone."],
    save: ["保存", "Save"],
    emptyName: ["请输入会话名称。", "Enter a chat name."],
    busyHint: ["请等待任务结束或先停止生成。", "Wait for the task to finish or stop generating first."],
    loading: ["正在加载…", "Loading…"],
    unclosed: ["历史中有未闭合的轮次 {}", "History contains an unfinished turn: {}"],
    reconnect: ["重新连接", "Reconnect"],
    copy: ["复制回答", "Copy answer"],
    copied: ["已复制", "Copied"],
    copyFailed: ["复制失败，请选择文本复制", "Copy failed. Select the text to copy it."],
    copyUnavailable: ["浏览器无法在此页面自动复制，请选择文本复制。", "Automatic copying is unavailable on this page. Select the text to copy it."],
    thinking: ["思考过程", "Thinking"],
    thinkingGap: ["思考过程（部分思考内容缺失）", "Thinking (some content is missing)"],
    pageChanged: ["历史分页已变化，请重新加载。", "History has changed. Please reload."],
    disconnected: ["实时连接已断开。", "Live connection lost."],
    travelChat: ["旅行会话", "Travel chat"],
};
const preferencesKey = "trip-agent.preferences";
function readPreferences() {
    let saved;
    try { saved = JSON.parse(localStorage.getItem(preferencesKey)); } catch { /* Use defaults. */ }
    return {language: saved?.language === "en" ? "en" : "zh-CN",
        theme: ["dark", "system"].includes(saved?.theme) ? saved.theme : "light"};
}
const preferences = readPreferences();
const systemTheme = window.matchMedia("(prefers-color-scheme: dark)");
const t = key => translations[key][preferences.language === "en" ? 1 : 0];
function label(node, key, value) {
    node.dataset.i18n = key;
    if (value !== undefined) node.dataset.value = value;
    node.textContent = t(key).replace("{}", () => node.dataset.value ?? "");
}
function applyTheme() {
    document.documentElement.dataset.theme = preferences.theme === "system"
        ? (systemTheme.matches ? "dark" : "light") : preferences.theme;
}
function applyLanguage() {
    document.documentElement.lang = preferences.language;
    for (const node of document.querySelectorAll("[data-i18n]")) label(node, node.dataset.i18n);
    for (const node of document.querySelectorAll("[data-label]")) {
        const text = t(node.dataset.label).replace("{}", () => node.dataset.value ?? "");
        node.setAttribute("aria-label", text);
        if (node.hasAttribute("title")) node.title = node.dataset.tooltip ? t(node.dataset.tooltip) : text;
    }
    $("question").placeholder = t("placeholder");
    $("title").textContent = state.sessionId ? (state.title ?? t("travelChat")) : t("untitled");
    controls();
}
const storageKey = "trip-agent.lastSession";
const state = {
    documents: [], documentRequest: null,
    sessions: [], offset: 0, more: false, listVersion: 0, listBusy: false, sessionAction: null,
    sessionId: null, history: [], incomplete: null, task: null, source: null, preview: null, reasoning: null,
    nextPosition: null, olderRequest: null,
    version: 0, loading: false, submitting: false, stopping: false,
    phase: "", error: "", retry: "", title: t("untitled")
};
const sessionUrl = id => "/sessions/" + encodeURIComponent(id);
const taskUrl = id => "/tasks/" + encodeURIComponent(id);

function displayError(error) {
    return error?.uiKey ? t(error.uiKey) : error?.message ?? error;
}

function appendError(node, error) {
    const detail = document.createElement("span");
    if (error.uiKey) label(detail, error.uiKey);
    else detail.textContent = error.message;
    if (node.textContent) node.append(" ");
    node.append(detail);
}

async function request(path, body, method = "GET", includeStatus = false) {
    let response;
    try {
        const binary = typeof Blob !== "undefined" && body instanceof Blob;
        response = await fetch(path, body === undefined ? {method} : {
            method, headers: {"Content-Type": binary ? "application/octet-stream" : "application/json"}, body: binary ? body : JSON.stringify(body)
        });
    } catch {
        throw Object.assign(new Error(t("network")), {uiKey: "network"});
    }
    if (response.status === 204) return null;
    let data;
    try {
        data = await response.json();
    } catch {
        throw Object.assign(new Error(t("unreadable")), {uiKey: "unreadable"});
    }
    if (!response.ok) {
        const error = new Error(typeof data?.detail === "string" ? data.detail : t("requestFailed"));
        if (typeof data?.detail !== "string") error.uiKey = "requestFailed";
        error.status = response.status;
        throw error;
    }
    return includeStatus ? {status: response.status, data} : data;
}

function element(tag, className, text) {
    const node = document.createElement(tag);
    node.className = className;
    node.textContent = text;
    return node;
}

function icon(name) {
    const namespace = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(namespace, "svg");
    svg.setAttribute("class", "icon");
    svg.setAttribute("aria-hidden", "true");
    const use = document.createElementNS(namespace, "use");
    use.setAttribute("href", "#icon-" + name);
    svg.append(use);
    return svg;
}

function closeSessionMenu() {
    document.querySelector(".session-actions:popover-open")?.hidePopover();
}

function navigation(show) {
    if (!show) closeSessionMenu();
    document.body.classList.toggle("nav-open", show);
    $("menu").setAttribute("aria-expanded", String(mobile.matches
        ? show : !document.body.classList.contains("sidebar-collapsed")));
}

function renderSessions() {
    const list = document.createDocumentFragment();
    for (const item of state.sessions) {
        const button = element("button", "", item.name);
        button.title = item.name;
        if (item.session_id === state.sessionId) button.setAttribute("aria-current", "page");
        button.onclick = () => selectSession(item.session_id, item.name);
        const row = element("div", "session-row", "");
        const toggle = element("button", "icon-button session-toggle", "");
        toggle.append(icon("more"));
        toggle.dataset.label = "actions";
        toggle.dataset.value = item.name;
        toggle.setAttribute("aria-label", t("actions").replace("{}", () => item.name));
        toggle.title = t("actions").replace("{}", () => item.name);
        toggle.setAttribute("aria-expanded", "false");
        const actions = element("div", "session-actions", "");
        actions.popover = "auto";
        toggle.popoverTargetElement = actions;
        actions.onbeforetoggle = event => {
            const open = event.newState === "open";
            toggle.setAttribute("aria-expanded", String(open));
            if (open) {
                const rect = toggle.getBoundingClientRect();
                const width = Math.min(164, window.innerWidth - 16);
                actions.style.left = Math.max(8, Math.min(rect.right - width, window.innerWidth - width - 8)) + "px";
                actions.style.top = rect.bottom + 96 <= window.innerHeight
                    ? rect.bottom + "px" : Math.max(8, rect.top - 96) + "px";
            }
        };
        const rename = element("button", "", "");
        const renameText = document.createElement("span");
        label(renameText, "rename");
        rename.append(icon("rename"), renameText);
        const remove = element("button", "delete", "");
        const removeText = document.createElement("span");
        label(removeText, "delete");
        remove.append(icon("delete"), removeText);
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
    const feedback = $("name-feedback");
    const rename = action === "rename";
    label($("dialog-title"), rename ? "renameChat" : "deleteChat");
    if (rename) dialog.removeAttribute("aria-describedby");
    else dialog.setAttribute("aria-describedby", "dialog-description");
    $("dialog-description").hidden = rename;
    label($("dialog-description"), "deleteNotice", item.name);
    input.hidden = !rename;
    input.value = item.name;
    input.removeAttribute("aria-invalid");
    feedback.hidden = true;
    label($("dialog-confirm"), rename ? "save" : "delete");
    $("dialog-confirm").className = rename ? "" : "delete";
    $("session-form").onsubmit = event => {
        event.preventDefault();
        const name = input.value.trim();
        if (rename && !name) {
            label(feedback, "emptyName");
            feedback.hidden = false;
            input.setAttribute("aria-invalid", "true");
            input.focus();
            return;
        }
        dialog.close();
        return manageSession(item, action, name);
    };
    dialog.showModal();
    if (rename) input.select();
    else $("dialog-cancel").focus();
}

async function manageSession(item, action, name) {
    if (!canManageSession() || !state.sessions.includes(item)) return;
    const feedback = $("session-feedback");
    delete feedback.dataset.i18n;
    feedback.textContent = "";
    const id = item.session_id;
    if (action === "rename" && name === item.name) return;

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
        appendError(feedback, error);
        if (error.status === 409) {
            const hint = document.createElement("span");
            label(hint, "busyHint");
            feedback.append(" ", hint);
        }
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
        appendError(feedback, error);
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
        if (id === state.sessionId) resetView(null, t("untitled"));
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
    $("upload").disabled = managing || state.loading || state.submitting || Boolean(task);
    $("document-list").inert = $("upload").disabled;
    $("sessions").inert = managing || state.submitting;
    $("more").disabled = managing || state.listBusy || state.submitting || state.loading;
    $("history-nav").hidden = state.nextPosition === null;
    $("older").disabled = !!state.olderRequest || state.loading || state.submitting;
    $("older").textContent = state.olderRequest ? t("loading") : t("older");
    const orphan = state.incomplete !== null && !(task?.kind === "turn" && task.turn === state.incomplete);
    const activity = $("activity");
    const phaseText = state.phase ? t(state.phase) : "";
    const phase = task?.kind === "turn" ? phaseText : "";
    activity.hidden = !phase;
    if (activity.textContent !== phase) activity.textContent = phase;
    const prefix = task?.kind === "compact" && phaseText ? t("compacting") : "";
    const notes = [displayError(state.error), phase ? "" : prefix + phaseText,
        orphan ? t("unclosed").replace("{}", state.incomplete) : ""];
    const text = notes.filter(Boolean).join("\n");
    if ($("feedback").textContent !== text) $("feedback").textContent = text;
    $("feedback").classList.toggle("error", Boolean(state.error));
    $("retry").hidden = !state.retry;
    $("retry").textContent = state.retry === "connect" ? t("reconnect") : t("reload");
    $("retry").disabled = managing || state.loading || state.submitting;
    $("send").hidden = Boolean(task);
    $("send").disabled = !($("question").value.trim()) || Boolean(task) ||
        managing || state.loading || state.submitting || state.retry === "load" || orphan;
    $("question").readOnly = state.submitting;
    $("stop").hidden = !task;
    $("stop").disabled = !task || state.loading || state.stopping || task.status === "cancelling";
    $("new-chat").disabled = managing || state.submitting;
    $("header-new").disabled = $("new-chat").disabled;
    $("reload").disabled = managing || state.submitting || state.loading;
}

function nearBottom(pane) {
    return pane.scrollHeight - pane.scrollTop - pane.clientHeight < 80;
}

function updateBottomButton() {
    $("bottom").hidden = nearBottom($("scroll"));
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
        const copy = element("button", "copy icon-button", "");
        copy.type = "button";
        copy.dataset.label = "copy";
        copy.title = t("copy");
        copy.setAttribute("aria-label", copy.title);
        const copyIcon = icon("copy");
        const check = icon("check");
        check.setAttribute("class", "icon copy-check");
        copy.append(copyIcon, check);
        const feedback = element("span", "copy-feedback", "");
        feedback.setAttribute("role", "status");
        let timer;
        copy.onclick = async () => {
            clearTimeout(timer);
            copy.classList.remove("copied");
            if (!navigator.clipboard?.writeText) {
                label(feedback, "copyUnavailable");
                return;
            }
            try {
                await navigator.clipboard.writeText(turn.assistant);
                copy.classList.toggle("copied", true);
                label(feedback, "copied");
                timer = setTimeout(() => {
                    copy.classList.remove("copied");
                    delete feedback.dataset.i18n;
                    feedback.textContent = "";
                }, 1800);
            } catch {
                label(feedback, "copyFailed");
            }
        };
        reply.append(renderMarkdown(turn.assistant), copy, feedback);
        list.append(reply);
    } else {
        const outcome = element("div", "outcome", "");
        label(outcome, turn.status === "error" ? "failed" : turn.status);
        list.append(outcome);
    }
}

function reasoningPanel(reasoning) {
    const panel = document.createElement("details");
    panel.id = "streaming-reasoning";
    panel.open = reasoning.expanded;
    panel.ontoggle = () => {
        if (panel === $("streaming-reasoning")) reasoning.expanded = panel.open;
    };
    const summary = element("summary", "", "");
    label(summary, reasoning.incomplete ? "thinkingGap" : "thinking");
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
    $("title").textContent = state.sessionId ? (state.title ?? t("travelChat")) : t("untitled");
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
    state.documents = [];
    state.documentRequest = null;
    $("document-list-error").textContent = "";
    renderDocuments();
    $("document-status").textContent = "";
    delete $("document-status").dataset.i18n;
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
    state.error = error;
    state.retry = retry;
    controls();
}

function invalidateOlderRequest() {
    state.olderRequest = null;
    delete $("older-feedback").dataset.i18n;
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
    delete feedback.dataset.i18n;
    feedback.textContent = "";
    controls();
    let anchor, previousTop;
    try {
        const result = await request(historyUrl() + "&position=" + position);
        if (!current()) return;
        if (!result.turns.length || (result.next_position ?? 0) + result.turns.length !== position) {
            label(feedback, "pageChanged");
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
        if (current()) appendError(feedback, error);
    } finally {
        if (current()) {
            state.olderRequest = null;
            controls();
            if (anchor) $("scroll").scrollTop += anchor.getBoundingClientRect().top - previousTop;
        }
    }
}

async function finish(v, snapshot) {
    invalidateOlderRequest();
    closeStream();
    clearTurnPreview();
    state.task = null;
    state.loading = true;
    state.stopping = false;
    state.phase = snapshot?.error ? "" : (snapshot?.status || "reading");
    state.error = snapshot?.error || "";
    state.retry = "";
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
    state.phase = snapshot.status;
    state.retry = subscribe ? "" : "connect";
    state.error = subscribe ? "" : {uiKey: "disconnected"};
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
    const phases = {"step/start": "running", "llm/start": "generating",
        "llm/end": "running", "tool/start": "tool", "tool/end": "running", "step/end": "running"};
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
                    if (panel) label(panel.firstChild, "thinkingGap");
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
            state.phase = phases[type] || state.task.status;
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
    void loadDocuments();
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
            resetView(null, t("untitled"));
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
    delete $("session-feedback").dataset.i18n;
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
        await request("/health");
        if (v !== state.version) return;
        await loadSessions(true);
        if (v !== state.version) return;
        if (state.sessionId) {
            await recover(v, "near");
        } else {
            const saved = localStorage.getItem(storageKey);
            if (saved) {
                const item = state.sessions.find(s => s.session_id === saved);
                await selectSession(saved, item?.name);
            }
        }
    } catch (error) {
        if (v !== state.version) return;
        if (error.status === 404 && state.sessionId) resetView(null, t("untitled"));
        else problem(error);
    } finally {
        if (v === state.version) {
            state.loading = false;
            render();
        }
    }
}

async function ensureSession(title, v) {
    if (state.sessionId) return;
    const name = Array.from(title.trim().replace(/[\r\n]+/g, " ")).slice(0, 30).join("");
    const {session_id: id} = await request("/sessions", {name}, "POST");
    if (state.version !== v) return;
    state.sessionId = id;
    state.title = $("title").textContent = name;
    localStorage.setItem(storageKey, id);
    await loadSessions(true);
}

function renderDocuments() {
    const list = document.createDocumentFragment();
    for (const doc of state.documents) {
        const row = element("div", "document-row", "");
        const remove = element("button", "quiet", "");
        label(remove, "delete");
        remove.onclick = () => changeDocument(null, doc);
        row.append(element("span", "", doc.filename + " · " + doc.size_bytes + " B"), remove);
        list.append(row);
    }
    $("document-list").replaceChildren(list);
    $("document-panel").hidden = !state.documents.length;
}

async function loadDocuments() {
    const id = state.sessionId, version = state.version, token = {};
    state.documentRequest = token;
    const current = () => state.documentRequest === token && version === state.version && id === state.sessionId;
    try {
        const docs = await request(sessionUrl(id) + "/documents");
        if (current()) {
            $("document-list-error").textContent = "";
            state.documents = docs;
            renderDocuments();
            return docs;
        }
    } catch (error) {
        if (current()) {
            const node = $("document-list-error");
            node.textContent = "";
            appendError(node, error);
        }
    }
}

async function changeDocument(file, doc) {
    if ($("upload").disabled) return;
    if (doc && !window.confirm(doc.filename + "\n" + t("removeFile"))) return;
    const v = state.version;
    const status = $("document-status");
    status.textContent = "";
    delete status.dataset.i18n;
    if (file) {
        let invalid;
        if (!/^.+\.(txt|md|markdown)$/i.test(file.name)) invalid = "invalidFormat";
        else if (!file.size) invalid = "emptyFile";
        else if (file.size > 1024 * 1024) invalid = "largeFile";
        if (invalid) {
            label(status, invalid);
            return;
        }
    }
    state.sessionAction = file ? "upload" : "delete-document";
    controls();
    let sent = false;
    let unknownDelete = false;
    try {
        if (file) {
            label(status, "indexing");
            await ensureSession(file.name, v);
            if (v !== state.version) return;
            sent = true;
            const result = await request(sessionUrl(state.sessionId) + "/documents?filename=" + encodeURIComponent(file.name), file, "POST", true);
            if (v === state.version) label(status, result.status === 200 ? "reusedFile" : "indexedFile");
        } else {
            sent = true;
            await request(sessionUrl(state.sessionId) + "/documents/" + encodeURIComponent(doc.document_id), undefined, "DELETE");
        }
    } catch (error) {
        if (v !== state.version) return;
        status.textContent = "";
        delete status.dataset.i18n;
        if (sent && (!error.status || error.status >= 500)) {
            if (file) {
                const note = document.createElement("span");
                label(note, "checkFiles");
                status.append(note);
            } else unknownDelete = true;
        }
        appendError(status, error);
    } finally {
        if (v === state.version) {
            const docs = state.sessionId ? await loadDocuments() : null;
            if (unknownDelete && docs) {
                const note = document.createElement("span");
                label(note, docs.some(item => item.document_id === doc.document_id) ? "presentFile" : "absentFile");
                status.append(" ", note);
            }
            state.sessionAction = null;
            controls();
        }
    }
}

$("upload").onclick = () => $("document-file").click();
$("document-file").onchange = event => {
    const file = event.target.files[0];
    event.target.value = "";
    if (file) return changeDocument(file, null);
};

async function submit(event) {
    event.preventDefault();
    if ($("send").disabled) return;
    const v = state.version;
    const question = $("question").value;
    const language = preferences.language;
    state.submitting = true;
    state.error = state.phase = state.retry = "";
    controls();
    try {
        if (!state.sessionId) {
            await ensureSession(question, v);
            if (v !== state.version) return;
            void loadDocuments();
        }
        const accepted = await request(sessionUrl(state.sessionId) + "/tasks", {question, language}, "POST");
        if (v !== state.version) return;
        state.task = {...accepted, session_id: state.sessionId, question, turn: null, kind: "turn"};
        state.phase = state.task.status;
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
            if (v === state.version) state.error = error;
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
        state.phase = state.task.status;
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
$("new-chat").onclick = () => { resetView(null, t("untitled")); $("question").focus(); };
$("ideas").onclick = event => {
    const idea = event.target.closest("[data-prompt]");
    if (idea && !state.submitting) {
        $("question").value = t(idea.dataset.prompt);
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
$("reload").onclick = () => {
    $("settings-dialog").close();
    if (document.body.classList.contains("nav-open")) toggleSidebar(false);
    return refresh();
};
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
    else {
        document.body.classList.toggle("sidebar-collapsed", !show);
        navigation(false);
    }
    $(show ? "close-sidebar" : "menu").focus();
}
$("menu").onclick = () => toggleSidebar(true);
$("close-sidebar").onclick = () => toggleSidebar(false);
$("header-new").onclick = $("new-chat").onclick;
$("dialog-close").onclick = $("dialog-cancel").onclick = () => $("session-dialog").close();
$("session-name").oninput = () => {
    $("session-name").removeAttribute("aria-invalid");
    $("name-feedback").hidden = true;
};
$("shade").onclick = () => toggleSidebar(false);
$("sidebar-scroll").onscroll = closeSessionMenu;
window.addEventListener("resize", closeSessionMenu);
mobile.addEventListener("change", () => navigation(false));

const sidebar = $("sidebar");
const sidebarResize = $("sidebar-resize");
const sidebarWidthKey = "trip-agent.sidebarWidth";
const sidebarWidthProperty = "--desktop-sidebar-width";
let savedSidebarWidth = Number(localStorage.getItem(sidebarWidthKey));
if (!Number.isFinite(savedSidebarWidth) || savedSidebarWidth < 0) savedSidebarWidth = 0;
function restoreSidebarWidth() {
    sidebar.style.setProperty(sidebarWidthProperty, savedSidebarWidth ? savedSidebarWidth + "px" : "");
}
restoreSidebarWidth();

let sidebarDrag = null;
sidebarResize.onpointerdown = event => {
    if (event.button !== 0 || event.pointerType !== "mouse") return;
    event.preventDefault();
    closeSessionMenu();
    sidebarDrag = {id: event.pointerId, x: event.clientX, width: sidebar.getBoundingClientRect().width};
    sidebarResize.setPointerCapture(event.pointerId);
    document.body.classList.toggle("sidebar-resizing", true);
};
sidebarResize.onpointermove = event => {
    if (event.pointerId !== sidebarDrag?.id) return;
    const width = sidebarDrag.width + (event.clientX - sidebarDrag.x);
    sidebar.style.setProperty(sidebarWidthProperty, width + "px");
};
sidebarResize.onpointerup = event => {
    if (event.pointerId !== sidebarDrag?.id || mobile.matches) return;
    const width = Math.round(sidebar.getBoundingClientRect().width);
    if (width && width !== Math.round(sidebarDrag.width)) {
        savedSidebarWidth = width;
        localStorage.setItem(sidebarWidthKey, String(width));
    }
};
sidebarResize.onlostpointercapture = event => {
    if (event.pointerId !== sidebarDrag?.id) return;
    sidebarDrag = null;
    restoreSidebarWidth();
    document.body.classList.remove("sidebar-resizing");
    resizeInput();
};

document.addEventListener("keydown", event => {
    if (event.key === "Escape" && document.body.classList.contains("nav-open") &&
        !$("session-dialog").open && !$("settings-dialog").open && !document.querySelector(":popover-open")) {
        toggleSidebar(false);
    }
});
const pane = $("scroll");
pane.onscroll = updateBottomButton;
$("bottom").onclick = () => {
    pane.scrollTop = pane.scrollHeight;
    $("question").focus({preventScroll: true});
    updateBottomButton();
};
const conversationResize = new ResizeObserver(updateBottomButton);
for (const node of [pane, $("messages"), $("activity"), $("history-nav")]) conversationResize.observe(node);
window.addEventListener("pagehide", closeStream);
window.addEventListener("pageshow", event => {
    if (!event.persisted) return;
    if (state.loading || state.submitting || state.sessionAction) {
        window.location.reload();
        return;
    }
    refresh();
});

$("settings").onclick = () => $("settings-dialog").showModal();
$("header-settings").onclick = $("settings").onclick;
$("settings-close").onclick = () => $("settings-dialog").close();
for (const key of ["language", "theme"]) {
    $(key).value = preferences[key];
    $(key).onchange = () => {
        preferences[key] = $(key).value;
        if (key === "language") applyLanguage();
        else applyTheme();
        localStorage.setItem(preferencesKey, JSON.stringify(preferences));
    };
}
systemTheme.addEventListener("change", () => { if (preferences.theme === "system") applyTheme(); });
applyTheme();
applyLanguage();
refresh();
