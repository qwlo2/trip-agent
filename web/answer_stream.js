"use strict";

const answerEscapes = {'"': '"', "\\": "\\", "/": "/", b: "\b", f: "\f", n: "\n", r: "\r", t: "\t"};

// 每个模型 Step 使用一个实例，只在 feed 调用期间收集本次的输出。
class AnswerStreamParser {
    constructor() {
        this.phase = "object";
        this.key = "";
        this.closers = [];
        this.escape = ""; // 空、反斜杠，或 u 加上已收到的十六进制位
        this.literal = "";
        this.high = "";
    }

    feed(delta) {
        const output = [];
        for (let i = 0; i < delta.length; i++) {
            if (this.phase === "done" || this.phase === "invalid") break;
            const ch = delta[i];
            if (this.phase === "keyString" || this.phase === "answer" || this.phase === "skipString") {
                this.#readString(ch, output);
            } else {
                this.#readStructure(ch);
            }
        }
        return output.join("");
    }

    #readString(ch, output) {
        if (this.escape === "\\") {
            if (ch === "u") {
                this.escape = "u";
                return;
            }
            ch = answerEscapes[ch];
            this.escape = "";
        } else if (this.escape) {
            if (/[0-9a-fA-F]/.test(ch)) {
                this.escape += ch;
                if (this.escape.length < 5) return;
                ch = String.fromCharCode(parseInt(this.escape.slice(1), 16));
                this.escape = "";
            } else {
                ch = undefined;
            }
        } else if (ch === "\\") {
            this.escape = "\\";
            return;
        } else if (ch === '"') {
            if (this.phase === "keyString") this.phase = "colon";
            else if (this.phase === "answer") this.phase = "done";
            else this.phase = this.closers.length ? "container" : "separator";
            if (this.high) output.push(this.high);
            this.high = "";
            return;
        } else if (ch < " ") {
            ch = undefined;
        }

        if (ch === undefined) {
            this.phase = "invalid";
            if (this.high) output.push(this.high);
            this.high = "";
        } else if (this.phase === "keyString") {
            this.key += ch;
        } else if (this.phase === "answer") {
            // 延迟一个高代理项；下一代码单元或字符串边界确定后一起交付。
            if (this.high) output.push(this.high);
            if (ch >= "\uD800" && ch <= "\uDBFF") {
                this.high = ch;
            } else {
                this.high = "";
                output.push(ch);
            }
        }
    }

    #readStructure(ch) {
        if (this.phase === "literal") {
            if (ch !== this.literal[0]) {
                this.phase = "invalid";
                return;
            }
            this.literal = this.literal.slice(1);
            if (!this.literal) this.phase = "separator";
            return;
        }
        if (this.phase === "number") {
            if (/[0-9.eE+-]/.test(ch)) return;
            this.phase = "separator"; // 数值后的当前字符仍需按分隔符处理。
        }
        if (" \t\r\n".includes(ch)) return;

        switch (this.phase) {
        case "object":
            this.phase = ch === "{" ? "firstKey" : "invalid";
            break;
        case "firstKey":
        case "key":
            if (ch === '"') this.phase = "keyString";
            else this.phase = this.phase === "firstKey" && ch === "}" ? "done" : "invalid";
            break;
        case "colon":
            this.phase = ch === ":" ? "value" : "invalid";
            break;
        case "value":
            if (this.key === "answer") {
                this.phase = ch === '"' ? "answer" : "invalid";
            } else if (ch === '"') {
                this.phase = "skipString";
            } else if (ch === "{" || ch === "[") {
                this.closers.push(ch === "{" ? "}" : "]");
                this.phase = "container";
            } else if (ch === "t" || ch === "f" || ch === "n") {
                this.literal = {t: "rue", f: "alse", n: "ull"}[ch];
                this.phase = "literal";
            } else {
                this.phase = /[0-9-]/.test(ch) ? "number" : "invalid";
            }
            this.key = "";
            break;
        case "container":
            // 跳过容器内容，仅跟踪引号和配对括号以定位顶层字段。
            if (ch === '"') this.phase = "skipString";
            else if (ch === "{" || ch === "[") this.closers.push(ch === "{" ? "}" : "]");
            else if (ch === "}" || ch === "]") {
                if (ch !== this.closers.pop()) this.phase = "invalid";
                else if (!this.closers.length) this.phase = "separator";
            }
            break;
        case "separator":
            if (ch === ",") this.phase = "key";
            else this.phase = ch === "}" ? "done" : "invalid";
            break;
        }
    }
}

if (typeof module !== "undefined") {
    module.exports = {AnswerStreamParser};
}
