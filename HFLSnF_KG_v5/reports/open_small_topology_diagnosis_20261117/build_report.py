"""把证据 JSON 内联进报告模板，产出单文件 HTML。

用法：python build_report.py
输出：OPEN小拓扑结果诊断.html（可直接用浏览器打开、分享）
"""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = os.path.join(HERE, "report_template.html")
EVIDENCE = os.path.join(HERE, "open_vs_metro_evidence.json")
OUTPUT = os.path.join(HERE, "OPEN小拓扑结果诊断.html")


def main():
    template = open(TEMPLATE, encoding="utf-8").read()
    evidence = json.load(open(EVIDENCE, encoding="utf-8"))

    # 曲线数据保留 5 位小数，减小体积；其余字段原样保留
    for group in evidence["groups"]:
        for run in group["runs"]:
            for key in ("curve_mrr", "curve_h1", "curve_h3", "curve_h10"):
                run[key] = [round(value, 5) for value in run[key]]

    payload = json.dumps(evidence, ensure_ascii=False, separators=(",", ":"))
    if "/*__EVIDENCE__*/ null" not in template:
        raise SystemExit("模板占位符缺失，请检查 report_template.html")

    html = template.replace("/*__EVIDENCE__*/ null", payload)
    with open(OUTPUT, "w", encoding="utf-8") as handle:
        handle.write(html)

    print("已生成", OUTPUT)
    print("模板字节", len(template.encode("utf-8")), "→ 成品字节", len(html.encode("utf-8")))


if __name__ == "__main__":
    main()
