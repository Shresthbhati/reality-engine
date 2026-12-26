with open('perception/camera_pose_graph.py', 'r') as f:
    content = f.read()

old = '''    rows: list[dict[str, Any]] = []
    order = list(dict.fromkeys(nodes))
    for i in range(len(order)):
        for j in range(i + 1, len(order)):
            for k in range(j + 1, len(order)):
                a, b, c = order[i], order[j], order[k]
                Rab, Rbc, Rac = _get(a, b), _get(b, c), _get(a, c)
                if Rab is None or Rbc is None or Rac is None:
                    continue
                rows.append({"a": a, "b": b, "c": c,
                             "residual_deg": round(rotation_angle_deg(Rbc @ R_ab @ Rac.T), 4)})
    rows.sort(key=lambda r: r["residual_deg"], reverse=True)
    return rows'''

new = '''    from engine.core.camera_pose_graph import cycle_residuals as _cycle_residuals

    return _cycle_residuals(nodes, edges)'''

if old in content:
    content = content.replace(old, new, 1)
    with open('perception/camera_pose_graph.py', 'w') as f:
        f.write(content)
    print('Replaced successfully')
else:
    print('Old string not found')
    lines = content.split('\n')
    for i in range(110, 160):
        print(f'{i+1}: {lines[i]!r}')