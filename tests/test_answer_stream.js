"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const {AnswerStreamParser} = require("../web/answer_stream.js");

function extract(chunks) {
    const parser = new AnswerStreamParser();
    return chunks.map(chunk => parser.feed(chunk)).join("");
}

const documents = {
    empty: '{"answer":"","used_session_ids":[]}',
    escapes: '{"answer":"引号\\"\\\\\\\\反斜杠\\/\\b\\f\\n\\r\\t","after":"忽略"}',
    unicode: '{"\\u0061nswer":"\\u676D\\u5DDE\\uD83D\\uDE80🚀"}',
    surrogates: '{"answer":"\\ud800A\\ud801\\ud802\\udfff\\udc00\\ud800"}',
    metadata: JSON.stringify({metadata: {items: [{answer: "内部"}, '}]\\"answer"']},
        used_session_ids: ["session-001"], n: -1.23e-27, yes: true, no: false,
        other: null, answer: "杭州"}, null, "\t").replace(/\n/g, "\r\n"),
};

for (const [name, content] of Object.entries(documents)) {
    test(name + "：整段、逐代码单元及任意单切分位置", () => {
        const expected = JSON.parse(content).answer;
        assert.equal(extract([content]), expected);
        assert.equal(extract(content.split("")), expected);
        for (let i = 0; i <= content.length; i++) {
            assert.equal(extract([content.slice(0, i), "", content.slice(i)]), expected);
        }
        assert.equal(extract(content.match(/[\s\S]{1,3}/g)), expected);
    });
}

test("仅返回本次已解码的字符", () => {
    const parser = new AnswerStreamParser();
    for (const [chunk, expected] of [
        ['{"ans', ""], ['wer":"杭', "杭"], ["州\\", "州"], ["", ""],
        ["n\\u67", "\n"], ["6", ""], ["D", "杭"], ['","other":', ""], ["", ""],
    ]) assert.equal(parser.feed(chunk), expected);
});

test("原始和转义的高代理项均等到下一代码单元", () => {
    for (const high of ["\\uD83D", "\uD83D"]) {
        for (const low of ["\\uDE80", "\uDE80"]) {
            const parser = new AnswerStreamParser();
            assert.equal(parser.feed('{"answer":"x' + high), "x");
            assert.equal(parser.feed(""), "");
            assert.equal(parser.feed(low), "🚀");
            assert.equal(parser.feed(high), "");
            assert.equal(parser.feed('"'), "\uD83D");
        }
    }
});

test("未闭合的非目标容器可以在下一片继续", () => {
    const parser = new AnswerStreamParser();
    assert.equal(parser.feed('{"x":[{"answer":"内部"}'), "");
    assert.equal(parser.feed(', "带 ] 的字符串"]'), "");
    assert.equal(parser.feed(',"answer":"正式'), "正式");
});

test("顶层对象或字段结构无效后永久停止", () => {
    for (const invalid of [
        '[{"answer":"外泄"}]', "~~~", '{"answer":1', '{"answer":{', '{"answer":null',
        '{"answer" "', '{"x":}', '{"x":nux', '{"x":123 "answer"', '{"x":"a" "answer"',
        '{"x":[{]', '{"x":"\\q', '{"x":{"key":"\t', '{"\\u00XY', '{\u00a0"answer"',
    ]) {
        const parser = new AnswerStreamParser();
        assert.equal(parser.feed(invalid), "");
        assert.equal(parser.feed(',"answer":"外泄"}'), "");
        assert.equal(parser.feed('{"answer":"重启"}'), "");
    }
});

test("非法转义、Unicode 或控制字符保留当片有效前缀", () => {
    for (const invalid of ["\\q", "\\u67G", "\n", "\u0000"]) {
        const parser = new AnswerStreamParser();
        assert.equal(parser.feed('{"answer":"之前'), "之前");
        assert.equal(parser.feed("安全" + invalid + "泄漏"), "安全");
        assert.equal(parser.feed('","answer":"后续"}'), "");
    }
});

test("第一个顶层 answer 闭合即结束预览", () => {
    const parser = new AnswerStreamParser();
    assert.equal(parser.feed('{"answer":"第一","answer":"第二"'), "第一");
    assert.equal(parser.feed(',"broken":'), "");
    assert.equal(parser.feed('{"answer":"另一个对象"}'), "");
    assert.equal(extract(['{}', '{"answer":"忽略"}']), "");
});
