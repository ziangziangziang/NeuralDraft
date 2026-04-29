import re
with open('moe_routing.svg') as f:
    content = f.read()

paths = re.findall(r'<path[^>]*marker-end[^>]*/>', content)
print(f'Total arrows: {len(paths)}')
for i, p in enumerate(paths):
    d = re.search(r'd="([^"]+)"', p)
    if d:
        raw = d.group(1)
        coords = re.findall(r'[-\d.]+', raw)
        nums = [float(x) for x in coords]
        pts = [(nums[j], nums[j+1]) for j in range(0, len(nums)-1, 2)]
        diagonals = []
        for j in range(1, len(pts)):
            du = abs(pts[j][0] - pts[j-1][0])
            dv = abs(pts[j][1] - pts[j-1][1])
            if du > 0.5 and dv > 0.5:
                diagonals.append((j, du, dv))
        if diagonals:
            stroke = re.search(r'stroke="([^"]+)"', p)
            print(f'Arrow {i} (stroke={stroke.group(1) if stroke else "?"}): {raw[:120]}')
            for j, du, dv in diagonals:
                print(f'  seg {j}: ({pts[j-1][0]:.2f},{pts[j-1][1]:.2f})->({pts[j][0]:.2f},{pts[j][1]:.2f}) du={du:.2f} dv={dv:.2f}')
            print()
