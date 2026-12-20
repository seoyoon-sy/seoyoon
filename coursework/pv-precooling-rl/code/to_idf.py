"""make_model.build() 가 만든 dict(epJSON) -> IDF 텍스트. 필드 순서는 E+ 26.1 예제 IDF 의 '!- 필드이름' 주석에서 읽는다."""
import re, glob, collections
norm = lambda s: re.sub(r'_+', '_', re.sub(r'[^a-z0-9]+', '_', s.lower())).strip('_')
MANUAL = {"Version": ["Version Identifier"], "Timestep": ["Number of Timesteps per Hour"],
          "Schedule:Constant": ["Name", "Schedule Type Limits Name", "Hourly Value"],
          "Output:Variable": ["Key Value", "Variable Name", "Reporting Frequency"]}

def load_fields(example_dir):
    fields = collections.defaultdict(list)
    for f in glob.glob(example_dir + '/*.idf') + glob.glob(example_dir + '/*/*.idf'):
        cur = None; names = []
        for line in open(f, errors='ignore').read().splitlines():
            code = line.split('!')[0]
            if cur is None:
                mm = re.match(r'^\s*([A-Za-z][\w:\-]*)\s*[,;]', code)
                if not mm: continue
                cur, names = mm.group(1), []
                if code.strip().endswith(';'):
                    if len(names) > len(fields[cur]): fields[cur] = names
                    cur = None
                continue
            c = re.search(r'!-\s*(.+?)\s*(\{.*\})?\s*$', line)
            if c: names.append(c.group(1))
            if ';' in code:
                if len(names) > len(fields[cur]): fields[cur] = names
                cur = None
    fields.update(MANUAL)
    return fields

def fmt(v):
    return "" if v is None else (repr(v) if isinstance(v, float) else str(v))

def obj_to_idf(kind, name, o, flist):
    vals = []                                              # (값, 필드이름)
    for fn in flist:
        n = norm(fn)
        if n == 'name' and not vals:
            vals.append((name, fn)); continue
        mv = re.match(r'x_y_z_vertex_(\d+)$', n)
        if mv:                                             # BuildingSurface 꼭짓점 = 3개 값
            k = int(mv.group(1)) - 1; vs = o.get('vertices', [])
            if k < len(vs):
                for ax in 'xyz':
                    vals.append((vs[k][f'vertex_{ax}_coordinate'], f'Vertex {k+1} {ax.upper()}-coordinate'))
            continue
        me = re.match(r'zone_equipment_(\d+)_(.+)$', n)
        if me:                                             # 장비 목록 (반복 그룹)
            k = int(me.group(1)) - 1; eq = o.get('equipment', [])
            vals.append((eq[k].get('zone_equipment_' + me.group(2)) if k < len(eq) else None, fn)); continue
        vals.append((o.get(n), fn))
    while vals and vals[-1][0] is None: vals.pop()        # 뒤쪽 빈 필드 제거
    lines = [kind + ","]
    for i, (v, fn) in enumerate(vals):
        end = ";" if i == len(vals) - 1 else ","
        lines.append(f"  {fmt(v)}{end}".ljust(46) + f"!- {fn}")
    return "\n".join(lines)

def to_idf(model, example_dir):
    fields = load_fields(example_dir); out = ["!- Auto-generated single classroom model (EnergyPlus 26.1)\n"]
    for kind, objs in model.items():
        if kind not in fields: raise KeyError(f"예제에서 필드 순서를 못 찾음: {kind}")
        for name, o in objs.items():
            out.append(obj_to_idf(kind, name, o, fields[kind]) + "\n")
    return "\n".join(out)
