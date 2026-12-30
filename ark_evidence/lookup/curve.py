"""Render an accessible, standalone chart for the repository homepage."""


def tradeoff_chart(rows, threshold):
    point = next(row for row in rows if row["threshold"] == threshold)
    count = point["total"]

    # The far right represents full abstention. Keep its missing support rate undefined.
    def x(value):
        return 104 + (value - 0.4) * 1620

    def y(value):
        return 442 - value * 5600

    grid = []
    for value in range(40, 101, 10):
        px = x(value / 100)
        grid.append(f'<text x="{px:g}" y="474" text-anchor="middle">{value}%</text>')
    for value in range(7):
        py = y(value / 100)
        grid.append(
            f'<path d="M104 {py:g}H1076" stroke="#d8e1e6"/>'
            f'<text x="82" y="{py + 6:g}" text-anchor="end">{value}%</text>'
        )
    coords = [(x(r["refusal"]), y(r["error_rate"])) for r in rows]
    line = " ".join(f"{px:.2f},{py:.2f}" for px, py in coords)
    dots = "".join(
        f'<circle cx="{px:.2f}" cy="{py:.2f}" r="4.5" fill="#235992"/>'
        for px, py in dict.fromkeys(coords)
    )
    cx, cy = x(point["refusal"]), y(point["error_rate"])
    rate = point["refusal"]
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="556" viewBox="0 0 1140 556"
 role="img" aria-labelledby="title desc" font-family="Arial, Helvetica, sans-serif">
<title id="title">Wrong answers and refusals across {len(rows)} thresholds</title>
<desc id="desc">At {threshold:g}, {point["wrong"]} of {count} responses were wrong and {point["refused"]} were refusals.</desc>
<rect width="1140" height="556" rx="16" fill="#f7fafb"/>
<g fill="#142e49">
<text x="48" y="49" font-size="28" font-weight="bold">Wrong answers vs. refusals</text>
<text x="1092" y="47" font-size="18" text-anchor="end">D + H calibration set   /   {count} questions</text>
<text x="48" y="86" font-size="17" fill="#47607a">Wrong answers (% of all questions)</text>
<g font-size="17" fill="#47607a">{"".join(grid)}</g>
<polyline points="{line}" fill="none" stroke="#235992" stroke-width="3.5" stroke-linejoin="round"/>
{dots}
<rect x="550" y="142" width="500" height="176" rx="12" fill="#e0f1ec"/>
<text x="580" y="184" font-size="23" font-weight="bold" fill="#126454">Shared threshold   /   {threshold:g}</text>
<g font-size="19">
<text x="580" y="225">{point["wrong"]} wrong answers   ·   {point["refused"]} refusals ({rate:.2%})</text>
<text x="580" y="261">{point["false_rejections"]} of {point["positive"]} answerable questions rejected</text>
<text x="580" y="294" font-size="16" fill="#365e57">Parameter lookup uses a separate threshold in the app.</text>
</g>
<path d="M{cx:g} {cy:g}V287H550" fill="none" stroke="#12725e" stroke-width="2" stroke-dasharray="6 5"/>
<circle cx="{cx:g}" cy="{cy:g}" r="9" fill="#12725e" stroke="white" stroke-width="3"/>
<text x="590" y="522" font-size="19" text-anchor="middle">Refusals (% of all questions)</text>
</g></svg>
"""
