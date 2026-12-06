"""Recolha OAI-PMH das teses e dissertações do RepositóriUM (fase F1 do PLANO.md).

Cada página de ListRecords fica em data/raw/<set>/page_NNNN.xml e o token seguinte em
data/raw/<set>/state.json, por isso uma recolha interrompida retoma onde parou. Os nomes
de todos os sets (coleções e comunidades) ficam em data/raw/sets.json.
No fim verifica que não há registos repetidos e que o nº de registos únicos bate com o
completeListSize anunciado pelo servidor; só então escreve o manifesto de handles. Se o manifesto
já existir (recolha original, no git), não o reescreve: só mostra as diferenças.

Uso (a partir da raiz do repositório):
    python -m src.dados.harvest                 # recolha completa, ou retoma
    python -m src.dados.harvest --max-pages 2   # teste: no máximo 2 páginas por set
"""
import argparse
import datetime as dt
import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import requests
import yaml

OAI = "{http://www.openarchives.org/OAI/2.0/}"


def fetch(session, cfg, params):
    """Faz um pedido GET ao servidor OAI-PMH, com novas tentativas e espera exponencial (5 s, 10 s, 20 s…).
    Usada pelo harvest_set e pelo harvest_set_names; devolve os bytes da resposta ou para com erro."""
    for attempt in range(cfg["max_retries"]):
        try:
            r = session.get(cfg["base_url"], params=params, timeout=cfg["timeout_s"])
            r.raise_for_status()
            return r.content
        except requests.RequestException as e:
            wait = 5 * 2 ** attempt
            print(f"  erro ({e}); nova tentativa em {wait} s")
            time.sleep(wait)
    raise RuntimeError(f"falhou após {cfg['max_retries']} tentativas: {params}")


def parse_page(content):
    """Lê uma página de ListRecords e devolve ([(identificador, datestamp, apagado)], token, completeListSize).
    Usada pelo harvest_set, durante a recolha, e pelo verify_and_write_manifest, ao reler as páginas.
    Para com erro se o servidor responder com um erro OAI-PMH."""
    root = ET.fromstring(content)
    err = root.find(f"{OAI}error")
    if err is not None:
        raise RuntimeError(f"erro OAI-PMH {err.get('code')}: {err.text}")
    lr = root.find(f"{OAI}ListRecords")
    headers = [
        (h.findtext(f"{OAI}identifier"), h.findtext(f"{OAI}datestamp"), h.get("status") == "deleted")
        for h in lr.iter(f"{OAI}header")
    ]
    tok = lr.find(f"{OAI}resumptionToken")
    if tok is None:  # resposta numa só página
        return headers, "", None
    size = tok.get("completeListSize")
    return headers, (tok.text or "").strip(), int(size) if size else None


def harvest_set(session, cfg, set_spec, max_pages=None):
    """Recolhe todas as páginas de um set (coleção) e grava cada uma em data/raw/<set>/page_NNNN.xml.
    Chamada pelo main() para cada set do config.yaml; guarda o token no state.json depois de cada página,
    por isso uma recolha interrompida retoma onde parou."""
    out = Path(cfg["raw_dir"]) / set_spec
    out.mkdir(parents=True, exist_ok=True)
    state_file = out / "state.json"
    if state_file.exists():
        state = json.loads(state_file.read_text())
    else:
        state = {"page": 0, "token": None, "done": False, "complete_list_size": None,
                 "started": dt.datetime.now().isoformat(timespec="seconds")}
    if state["done"]:
        print(f"{set_spec}: já completo ({state['page']} páginas)")
        return

    n = 0
    while max_pages is None or n < max_pages:
        if state["token"]:
            # Com token, o OAI-PMH não aceita outros argumentos; o requests codifica o token no URL.
            params = {"verb": "ListRecords", "resumptionToken": state["token"]}
        else:
            params = {"verb": "ListRecords", "metadataPrefix": cfg["metadata_prefix"], "set": set_spec}
        headers, token, size = parse_page(content := fetch(session, cfg, params))

        state["page"] += 1
        (out / f"page_{state['page']:04d}.xml").write_bytes(content)
        state["token"] = token
        state["done"] = not token
        state["complete_list_size"] = size or state["complete_list_size"]
        state_file.write_text(json.dumps(state, indent=2))
        print(f"{set_spec}: página {state['page']} ({len(headers)} registos; "
              f"anunciados {state['complete_list_size']})")

        n += 1
        if state["done"]:
            break
        time.sleep(cfg["delay_s"])


def harvest_set_names(session, cfg):
    """Pede a lista de todos os sets (ListSets) e grava os nomes em data/raw/sets.json, se ainda não existir.
    Chamada pelo main(); os nomes das comunidades dão a escola aos registos sem sdum.uoei (build_corpus.py)."""
    out = Path(cfg["raw_dir"]) / "sets.json"
    if out.exists():
        return
    names, params = {}, {"verb": "ListSets"}
    while True:
        root = ET.fromstring(fetch(session, cfg, params))
        for s in root.iter(f"{OAI}set"):
            names[s.findtext(f"{OAI}setSpec")] = s.findtext(f"{OAI}setName")
        tok = root.find(f".//{OAI}resumptionToken")
        if tok is None or not (tok.text or "").strip():
            break
        params = {"verb": "ListSets", "resumptionToken": tok.text.strip()}
        time.sleep(cfg["delay_s"])
    if tok is not None and tok.get("completeListSize"):
        assert len(names) == int(tok.get("completeListSize")), "ListSets incompleto ou repetido"
    out.write_text(json.dumps(names, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"sets: {len(names)} nomes guardados em {out}")


def read_manifest(path):
    """Lê o manifesto (data_manifest/handles.txt, o retrato da recolha original) e devolve o conjunto dos IDs.
    Usada pelo verify_and_write_manifest, pelo build_corpus (só aceita registos do manifesto) e pela demo."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return {line.split("\t")[0] for line in lines if line and not line.startswith(("#", "identifier\t"))}


def verify_and_write_manifest(cfg):
    """Relê as páginas de cada set, verifica que não há registos repetidos e que os únicos batem com o
    completeListSize, e escreve o manifesto. Chamada pelo main() no fim da recolha; se o manifesto já
    existir (está no git), nunca o reescreve: só mostra as diferenças."""
    rows, all_done = [], True
    for set_spec, kind in cfg["sets"].items():
        out = Path(cfg["raw_dir"]) / set_spec
        state = json.loads((out / "state.json").read_text())
        seen, n_headers = {}, 0
        for page in sorted(out.glob("page_*.xml")):
            headers, _, _ = parse_page(page.read_bytes())
            n_headers += len(headers)
            for ident, stamp, deleted in headers:
                seen[ident] = (stamp, deleted)
        n_deleted = sum(deleted for _, deleted in seen.values())
        expected = state["complete_list_size"]
        print(f"{set_spec} ({kind}): {state['page']} páginas, {n_headers} registos, {len(seen)} únicos, "
              f"{n_deleted} apagados; anunciados {expected}; completo: {state['done']}")

        # Páginas repetidas não dão erro do servidor: só se apanham assim.
        assert n_headers == len(seen), f"{set_spec}: {n_headers - len(seen)} registos repetidos entre páginas"
        if state["done"]:
            assert len(seen) == expected, f"{set_spec}: {len(seen)} únicos != {expected} anunciados"
        all_done &= state["done"]
        rows += [(ident, set_spec, stamp) for ident, (stamp, deleted) in sorted(seen.items()) if not deleted]

    if not all_done:
        print("Recolha incompleta: manifesto não escrito.")
        return
    manifest = Path(cfg["manifest"])
    if manifest.exists():
        # O manifesto é o retrato da recolha original e está no git: nunca o reescrever.
        old, new = read_manifest(manifest), {r[0] for r in rows}
        print(f"Manifesto existente mantido ({len(old)} registos): {len(old - new)} já não estão no "
              f"repositório; {len(new - old)} registos novos serão ignorados pelo build_corpus.")
        return
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("w", encoding="utf-8") as f:
        f.write(f"# fonte: {cfg['base_url']}  recolha: {dt.date.today().isoformat()}\n")
        f.write("identifier\tset\tdatestamp\n")
        f.writelines("\t".join(r) + "\n" for r in rows)
    print(f"Manifesto: {manifest} ({len(rows)} registos)")


def main():
    """Ponto de entrada (python -m src.dados.harvest [--max-pages N]): recolhe os sets do config.yaml,
    depois os nomes dos sets, e no fim verifica a recolha e escreve o manifesto."""
    ap = argparse.ArgumentParser(description="Recolha OAI-PMH do RepositóriUM")
    ap.add_argument("--max-pages", type=int, help="máximo de páginas por set nesta execução (testes)")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))["harvest"]
    session = requests.Session()
    session.headers["User-Agent"] = cfg["user_agent"]
    for set_spec in cfg["sets"]:
        harvest_set(session, cfg, set_spec, args.max_pages)
    harvest_set_names(session, cfg)
    verify_and_write_manifest(cfg)


if __name__ == "__main__":
    main()
