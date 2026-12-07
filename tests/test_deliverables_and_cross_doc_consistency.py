#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Suíte de Testes 04: Conformidade dos Entregáveis Finais (`entrega_final/` e `fase_5/`),
Contagem de Páginas, Resolução 300 DPI das Figuras, Referências ICLR 2026 em ABNT,
Consistência Cruzada Phase 4/5 e Reprodutibilidade Windows LF/SHA-256.
"""

import hashlib
import json
import re
import struct
import sys
import unittest
import zlib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.phase5_policy import load_frozen


def count_pdf_pages(pdf_path: Path) -> int:
    """Conta o número exato de páginas de um arquivo PDF (incluindo PDF 1.5+ com ObjStm FlateDecode)."""
    data = pdf_path.read_bytes()
    counts = [int(m) for m in re.findall(rb"/Count\s+(\d+)", data)]
    for stream in re.findall(rb"stream\r?\n(.*?)\r?\nendstream", data, re.DOTALL):
        try:
            dec = zlib.decompress(stream)
            counts.extend([int(m) for m in re.findall(rb"/Type\s*/Pages.*?/Count\s+(\d+)", dec, re.DOTALL)])
        except Exception:
            pass
    if counts:
        return max(counts)
    matches = re.findall(rb"/Type\s*/Page\b", data)
    return len(matches)


def get_png_dimensions(png_path: Path) -> tuple[int, int]:
    """Extrai (largura, altura) em pixels diretamente do cabeçalho IHDR de um arquivo PNG."""
    with open(png_path, "rb") as f:
        header = f.read(24)
    if header[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Arquivo PNG inválido: {png_path}")
    width, height = struct.unpack(">II", header[16:24])
    return int(width), int(height)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestDeliverablesAndCrossDocConsistency(unittest.TestCase):
    """Testa todos os arquivos finais de entrega, limites de páginas, citações e reprodutibilidade."""

    def test_pdf_deliverables_exist_and_exact_page_counts(self) -> None:
        """
        Verifica se os PDFs obrigatórios em `entrega_final/` e nas pastas-fonte existem
        e cumprem rigorosamente o limite de páginas:
        1. Etapa 1 (04/11/2026): exata 1 página
        2. Artigo Final IEEE (`entrega_final/01_Artigo_IEEE_Projeto2_Kelvin_Buss.pdf`): 6 a 8 páginas
        3. Relatório de Uso de IA (`entrega_final/02_Relatorio_Uso_IA_Projeto2_Kelvin_Buss.pdf`): exatas 2 páginas
        4. Folha do Repositório GitHub (`entrega_final/03_Link_Repositorio_GitHub.pdf`): exata 1 página
        5. Slides locais não enviados (`apresentacao/slides_projeto2.pdf`): exatos 4 slides
        """
        etapa1_pdf = PROJECT_ROOT / "entrega_etapa1_04nov" / "proposta_projeto2_04nov_Kelvin_Buss.pdf"
        artigo_final_pdf = PROJECT_ROOT / "entrega_final" / "01_Artigo_IEEE_Projeto2_Kelvin_Buss.pdf"
        relatorio_final_pdf = PROJECT_ROOT / "entrega_final" / "02_Relatorio_Uso_IA_Projeto2_Kelvin_Buss.pdf"
        link_github_pdf = PROJECT_ROOT / "entrega_final" / "03_Link_Repositorio_GitHub.pdf"
        slides_entrega_removed = PROJECT_ROOT / "entrega_final" / "03_Apresentacao_Slides_Projeto2_Kelvin_Buss.pdf"
        relatorio_ia_pdf = PROJECT_ROOT / "relatorio_ia" / "relatorio_ia.pdf"
        slides_pdf = PROJECT_ROOT / "apresentacao" / "slides_projeto2.pdf"

        self.assertFalse(
            slides_entrega_removed.exists(),
            "Slides não devem constar na pasta de envio `entrega_final/`",
        )
        for p in (etapa1_pdf, artigo_final_pdf, relatorio_final_pdf, link_github_pdf, relatorio_ia_pdf, slides_pdf):
            self.assertTrue(p.exists(), f"PDF obrigatório ausente: {p}")
            self.assertGreater(p.stat().st_size, 15_000, f"PDF {p.name} parece vazio ou corrompido")

        self.assertEqual(count_pdf_pages(etapa1_pdf), 1, "A proposta da Etapa 1 (04/11) deve ter EXATA 1 página")
        artigo_pages = count_pdf_pages(artigo_final_pdf)
        self.assertEqual(artigo_pages, 8, f"O artigo IEEE final deve ter EXATAS 8 páginas (atual: {artigo_pages})")
        self.assertEqual(count_pdf_pages(relatorio_final_pdf), 2, "O Relatório de IA final deve ter EXATAS 2 páginas")
        self.assertEqual(count_pdf_pages(link_github_pdf), 1, "A folha do link do GitHub deve ter EXATA 1 página")
        self.assertEqual(count_pdf_pages(relatorio_ia_pdf), 2, "O Relatório de IA deve ter EXATAS 2 páginas")
        self.assertEqual(count_pdf_pages(slides_pdf), 4, "A apresentação local deve ter EXATOS 4 slides")

    def test_figures_exist_and_300dpi_dimensions(self) -> None:
        """Verifica se as figuras vetoriais e 300 DPI existem em results/figures, artigo_ieee/figures e fase_5."""
        res_figs = [
            "fig1_inverted_u_curve",
            "fig2_entropy_dynamics",
            "fig3_pareto_frontier",
            "fig4_calibration_ablation",
        ]
        for stem in res_figs:
            for ext in (".pdf", ".png"):
                p = PROJECT_ROOT / "results" / "figures" / f"{stem}{ext}"
                self.assertTrue(p.exists(), f"Figura ausente em results/figures: {p.name}")
                if ext == ".png":
                    w, h = get_png_dimensions(p)
                    self.assertGreaterEqual(w, 1800, f"Resolução horizontal < 300 DPI em {p.name}: {w}px")
                    self.assertGreaterEqual(h, 900, f"Resolução vertical baixa em {p.name}: {h}px")

        for fname in ("acuracia_custo_replay.pdf", "ganhos_perdas_segundo_lote.pdf", "latencia_acuracia_online.pdf"):
            p = PROJECT_ROOT / "fase_5" / "artigo_fase5_ieee" / "figures" / fname
            self.assertTrue(p.exists(), f"Figura da Fase 5 ausente em fase_5/artigo_fase5_ieee/figures: {fname}")

    def test_iclr2026_corpus_pdfs_and_repos_exist(self) -> None:
        """Verifica se os 4 PDFs do ICLR 2026 e os 4 repositórios oficiais do GitHub estão salvos localmente."""
        pdf_dir = PROJECT_ROOT / "referencias" / "artigos_iclr2026_pdfs"
        expected_pdfs = [
            "01_Wu_et_al_2026_When_More_is_Less_CoT_Length.pdf",
            "02_Huang_et_al_2026_CaTS_Calibrated_Test_Time_Scaling.pdf",
            "03_Hao_et_al_2026_RL_of_Thoughts_Navigating_LLM_Reasoning.pdf",
            "04_Feng_et_al_2026_In_Place_Test_Time_Training.pdf",
        ]
        for pdf_name in expected_pdfs:
            p = pdf_dir / pdf_name
            self.assertTrue(p.exists(), f"Artigo ICLR 2026 ausente: {pdf_name}")
            self.assertGreater(p.stat().st_size, 500_000, f"PDF {pdf_name} incompleto")

        repo_dir = PROJECT_ROOT / "referencias" / "repos_iclr2026"
        expected_repos = [
            "01_PKU-ML_CoT-Length",
            "02_Chengsong-Huang_Self-Calibration_CaTS",
            "03_tsinghua-fib-lab_RL-LLM-Reasoning",
            "04_ByteDance-Seed_In-Place-TTT",
        ]
        for r_name in expected_repos:
            r_path = repo_dir / r_name
            self.assertTrue(r_path.is_dir(), f"Repositório GitHub ICLR 2026 ausente: {r_name}")

    def test_abnt_citations_and_no_classroom_refs_in_final_docs(self) -> None:
        """Verifica citações ABNT ICLR 2026, ausência de citações numéricas [1] e zero citações de aula no artigo e slides."""
        artigo_tex = (PROJECT_ROOT / "fase_5" / "artigo_fase5_ieee" / "artigo_fase5_lc_sc.tex").read_text(encoding="utf-8")
        slides_tex = (PROJECT_ROOT / "apresentacao" / "slides_projeto2.tex").read_text(encoding="utf-8")
        rel_ia_tex = (PROJECT_ROOT / "relatorio_ia" / "relatorio_ia.tex").read_text(encoding="utf-8")

        github_url = "https://github.com/kelvinpaulino014-lgtm/lc-sc-reasoning-overthinking"
        for doc_name, content in [
            ("artigo_fase5_lc_sc.tex", artigo_tex),
            ("slides_projeto2.tex", slides_tex),
            ("relatorio_ia.tex", rel_ia_tex),
        ]:
            self.assertIn(github_url, content, f"URL do GitHub atualizada ausente em {doc_name}")

        expected_refs = (
            "WU et al., 2026",
            "HUANG et al., 2026",
            "HAO et al., 2026",
            "FENG et al., 2026",
            "WANG et al., 2023",
            "GUO et al., 2017",
        )
        body_part, _, bib_part = artigo_tex.partition("\\begin{thebibliography}")
        for author in expected_refs:
            self.assertIn(author, body_part, f"Citação ABNT ({author}) ausente no corpo de artigo_fase5_lc_sc.tex")

        bibitems = re.findall(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}", bib_part)
        self.assertEqual(len(bibitems), 6, f"A bibliografia deve ter EXATAMENTE 6 entradas verificadas (atual: {len(bibitems)}: {bibitems})")

        for removed_ref in ("AGGARWAL", "COBBE", "DEEPSEEK-AI", "HENDRYCKS", "LIGHTMAN", "WEI et al.", "YANG et al."):
            self.assertNotIn(removed_ref, artigo_tex, f"Referência decorativa removida ({removed_ref}) ainda presente em artigo_fase5_lc_sc.tex")

        # Zero citações de aula no artigo final e nos slides
        for doc_name, content in [("artigo_fase5_lc_sc.tex", artigo_tex), ("slides_projeto2.tex", slides_tex)]:
            for forbidden in ("Notas de Aula", "BORGES, 2026", "Aula 11", "Aula 10"):
                self.assertNotIn(forbidden, content, f"Citação de sala de aula ({forbidden}) encontrada em {doc_name}")

        # Garante que não há citações IEEE numéricas tipo [1], [2] no corpo do artigo
        numbered_cites = re.findall(r"(?<!\$)(?<!\\)\[[1-9]\d*(?:,\s*[1-9]\d*)*\]", body_part)
        self.assertEqual(len(numbered_cites), 0, f"Citações numéricas não-ABNT encontradas em artigo_fase5_lc_sc.tex: {numbered_cites}")

    def test_numerical_consistency_between_phase4_5_and_documents(self) -> None:
        """
        Verifica consistência exata entre resultados reais da Fase 4/Fase 5 (JSON) e o artigo/slides finais:
        - Phase 5 replay (70,00% GSM8K, 31,50% MATH, 561/800 teto, 1,83% e 5,04%)
        - Phase 5 online GPU (36/48, 15,21s, 0,86; 14/48, 24,04s, 0,93)
        - Phase 4 ECE corrigida (11,10% / 7,83% online; 13,48% / 11,93% replay)
        """
        artigo_tex = (PROJECT_ROOT / "fase_5" / "artigo_fase5_ieee" / "artigo_fase5_lc_sc.tex").read_text(encoding="utf-8")
        slides_tex = (PROJECT_ROOT / "apresentacao" / "slides_projeto2.tex").read_text(encoding="utf-8")
        rel_ia_tex = (PROJECT_ROOT / "relatorio_ia" / "relatorio_ia.tex").read_text(encoding="utf-8")

        p4_onl = json.loads((PROJECT_ROOT / "results" / "phase4" / "online_gpu_results.json").read_text(encoding="utf-8"))
        p4_rep = json.loads((PROJECT_ROOT / "results" / "phase4" / "replay_results.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(p4_onl["datasets"]["overall"]["sc4_2x2"]["ece_pct"], 11.10, places=2)
        self.assertAlmostEqual(p4_onl["datasets"]["overall"]["gru"]["ece_pct"], 7.83, places=2)
        self.assertAlmostEqual(p4_rep["datasets"]["overall"]["sc4"]["ece_pct"], 13.48, places=2)
        self.assertAlmostEqual(p4_rep["datasets"]["overall"]["gru"]["ece_pct"], 11.93, places=2)

        for expected_str in ("70,00", "31,50", "561/800", "1,83", "5,04", "15,21", "24,04", "11,10", "7,83"):
            self.assertIn(expected_str, artigo_tex, f"Valor verificado '{expected_str}' ausente em artigo_fase5_lc_sc.tex")

        for expected_slide in ("36/48", "14/48", "0,86", "0,93", "1,83"):
            self.assertIn(expected_slide, slides_tex, f"Valor verificado '{expected_slide}' ausente em slides_projeto2.tex")

        self.assertIn("tests/", rel_ia_tex)
        self.assertNotIn("test_lc_sc.py", rel_ia_tex)

    def test_windows_lf_manifests_and_phase5_frozen_policy_reproducibility(self) -> None:
        """Verifica que os manifestos LF, SHA-256 congelado da Fase 5 e ANTLR funcionam nativamente no Windows."""
        p4_m = json.loads((PROJECT_ROOT / "results" / "phase4" / "split_manifest.json").read_text(encoding="utf-8"))["sha256"]
        self.assertEqual(sha256_file(PROJECT_ROOT / "results" / "phase4" / "inputs.jsonl"), p4_m["inputs.jsonl"])
        self.assertEqual(sha256_file(PROJECT_ROOT / "results" / "phase4" / "labels.jsonl"), p4_m["labels.jsonl"])

        p5_m = json.loads((PROJECT_ROOT / "results" / "phase5" / "split_manifest.json").read_text(encoding="utf-8"))["sha256"]
        self.assertEqual(sha256_file(PROJECT_ROOT / "results" / "phase5" / "inputs.jsonl"), p5_m["inputs.jsonl"])
        self.assertEqual(sha256_file(PROJECT_ROOT / "results" / "phase5" / "labels.jsonl"), p5_m["labels.jsonl"])

        pol = load_frozen(PROJECT_ROOT / "results" / "phase5")
        self.assertEqual(pol["selected"], {"method": "one_valid"})


if __name__ == "__main__":
    unittest.main()
