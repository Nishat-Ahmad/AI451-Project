"""
Generates a comprehensive, publication-quality academic PDF report for the LoRA project.
Uses ReportLab to format text, tables, formulas, and high-resolution empirical plots.
"""
import os
import sys

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
OUTPUT_PDF = os.path.join(PROJECT_ROOT, "LoRA_Project_Report.pdf")


class NumberedCanvas(canvas.Canvas):
    """Two-pass canvas to dynamically compute and print total page numbers."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count):
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#718096"))

        # Running header (pages 2+)
        if self._pageNumber > 1:
            self.drawString(
                54,
                11 * inch - 36,
                "LoRA: Low-Rank Adaptation of Large Language Models — Project Report",
            )
            self.setStrokeColor(colors.HexColor("#E2E8F0"))
            self.setLineWidth(0.5)
            self.line(54, 11 * inch - 40, 8.5 * inch - 54, 11 * inch - 40)

        # Running footer
        page_str = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(8.5 * inch - 54, 30, page_str)
        self.drawString(
            54, 30, "NLP Course Project | Nishat Ahmad (u2023574) & Riyan Javed Shah (2023494)"
        )
        self.setStrokeColor(colors.HexColor("#E2E8F0"))
        self.setLineWidth(0.5)
        self.line(54, 40, 8.5 * inch - 54, 40)

        self.restoreState()


def create_report():
    doc = SimpleDocTemplate(
        OUTPUT_PDF,
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54,
    )

    styles = getSampleStyleSheet()

    # Custom Color Palette
    primary = colors.HexColor("#1A365D")    # Deep Navy
    secondary = colors.HexColor("#2B6CB0")  # Slate Blue
    charcoal = colors.HexColor("#2D3748")   # Body text
    accent = colors.HexColor("#C53030")     # Muted Crimson
    bg_light = colors.HexColor("#F7FAFC")
    border_c = colors.HexColor("#E2E8F0")

    # Typography Styles
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=24,
        textColor=primary,
        alignment=1,  # Center
        spaceAfter=8,
    )

    subtitle_style = ParagraphStyle(
        "DocSubTitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=11,
        leading=15,
        textColor=secondary,
        alignment=1,
        spaceAfter=12,
    )

    meta_style = ParagraphStyle(
        "MetaText",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=9,
        leading=13,
        textColor=charcoal,
        alignment=1,
        spaceAfter=14,
    )

    h1_style = ParagraphStyle(
        "Header1",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=17,
        textColor=primary,
        spaceBefore=14,
        spaceAfter=6,
        keepWithNext=True,
    )

    h2_style = ParagraphStyle(
        "Header2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=10.5,
        leading=14,
        textColor=secondary,
        spaceBefore=10,
        spaceAfter=4,
        keepWithNext=True,
    )

    body_style = ParagraphStyle(
        "BodyDark",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=9,
        leading=13,
        textColor=charcoal,
        spaceAfter=6,
    )

    bullet_style = ParagraphStyle(
        "BulletText",
        parent=body_style,
        leftIndent=14,
        firstLineIndent=-10,
        spaceAfter=3,
    )

    abstract_style = ParagraphStyle(
        "AbstractText",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=8.5,
        leading=12.5,
        textColor=charcoal,
        leftIndent=20,
        rightIndent=20,
        spaceAfter=8,
    )

    caption_style = ParagraphStyle(
        "CaptionStyle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8,
        leading=10,
        textColor=secondary,
        alignment=1,
        spaceBefore=4,
        spaceAfter=10,
    )

    th_style = ParagraphStyle(
        "THStyle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8,
        leading=10,
        textColor=colors.white,
        alignment=1,
    )

    td_style = ParagraphStyle(
        "TDStyle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.8,
        leading=10,
        textColor=charcoal,
        alignment=1,
    )

    td_left = ParagraphStyle(
        "TDLeft",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.8,
        leading=10,
        textColor=charcoal,
        alignment=0,
    )

    formula_style = ParagraphStyle(
        "FormulaStyle",
        parent=styles["Normal"],
        fontName="Courier-Bold",
        fontSize=9.5,
        leading=13,
        textColor=primary,
        alignment=1,
        spaceBefore=4,
        spaceAfter=4,
    )

    story = []

    # -------------------------------------------------------------
    # Title & Metadata Banner
    # -------------------------------------------------------------
    story.append(Spacer(1, 4))
    story.append(Paragraph("Low-Rank Adaptation of Large Language Models (LoRA)", title_style))
    story.append(Paragraph("A From-Scratch PyTorch Implementation and Empirical Analysis on RoBERTa", subtitle_style))
    story.append(Paragraph("Authors: Nishat Ahmad (u2023574) &nbsp;|&nbsp; Riyan Javed Shah (2023494)<br/>Course: Natural Language Processing (NLP) &nbsp;|&nbsp; Reference Paper: Edward Hu et al. (ICLR 2022)", meta_style))
    story.append(HRFlowable(width="100%", thickness=1.5, color=primary, spaceAfter=10))

    # -------------------------------------------------------------
    # Abstract
    # -------------------------------------------------------------
    story.append(Paragraph("<b>Abstract</b>", h2_style))
    story.append(Paragraph(
        "Adapting pre-trained transformer language models via full fine-tuning requires updating and storing complete checkpoint copies for every downstream task, creating severe memory and storage bottlenecks. In this project, we implement Low-Rank Adaptation (LoRA) from scratch in PyTorch without external PEFT libraries. We freeze the weights of a 125M parameter <code>RoBERTa-base</code> backbone and inject trainable rank decomposition matrices into the multi-head self-attention query (Wq) and value (Wv) linear projections. We evaluate our implementation on GLUE benchmark tasks: MRPC (sentence-pair paraphrase detection) and SST-2 (sentiment classification) on an NVIDIA GeForce RTX 5060 Laptop GPU. LoRA achieves <b>87.99% accuracy on MRPC</b> and <b>93.69% accuracy on SST-2</b> while updating <b>under 1% of the total model parameters</b> and reducing training VRAM by nearly 3x. Furthermore, single-batch inference latency benchmarks confirm that weight merging completely eliminates adapter overhead, achieving <b>0.0% added latency</b>. Finally, singular value decomposition (SVD) and Grassmann subspace similarity analysis across ranks r in {1, 2, 4, 8, 16} empirically verify that downstream task adaptation has an intrinsically low rank.",
        abstract_style,
    ))
    story.append(HRFlowable(width="100%", thickness=0.5, color=border_c, spaceAfter=8))

    # -------------------------------------------------------------
    # 1. Introduction & Problem Statement
    # -------------------------------------------------------------
    story.append(Paragraph("1. Introduction & Motivation", h1_style))
    story.append(Paragraph(
        "Fine-tuning large pre-trained language models on downstream domain-specific datasets is the predominant paradigm in modern NLP. However, full fine-tuning (updating all parameters) scales poorly: for a model with tens or hundreds of millions of parameters, a distinct full copy must be saved for every new task. This introduces severe I/O, deployment, and memory bottlenecks.",
        body_style,
    ))
    story.append(Paragraph(
        "Earlier parameter-efficient alternatives present fundamental trade-offs:",
        body_style,
    ))
    story.append(Paragraph(
        "• <b>Sequential Adapter Layers (Houlsby et al., 2019):</b> Insert bottleneck layers sequentially between transformer blocks. Because they extend neural network depth, they serialize compute operations and introduce 15%–40% latency overhead in online, single-batch inference.",
        bullet_style,
    ))
    story.append(Paragraph(
        "• <b>Prefix & Prompt Tuning (Li & Liang, 2021):</b> Prepend trainable continuous virtual tokens. They often prove unstable to optimize and directly reduce the usable context length available for actual downstream input tokens.",
        bullet_style,
    ))
    story.append(Paragraph(
        "<b>The LoRA Hypothesis:</b> Drawing on intrinsic dimensionality findings, Hu et al. (2021) hypothesized that the weight updates (ΔW) during downstream adaptation also reside on a low intrinsic rank. LoRA parameterizes the update using two small low-rank matrices running in parallel with frozen base weights, enabling zero added latency during inference via direct weight merging.",
        body_style,
    ))

    # -------------------------------------------------------------
    # 2. Mathematical Formulation & Implementation
    # -------------------------------------------------------------
    story.append(Paragraph("2. Mathematical Formulation & Architecture", h1_style))
    story.append(Paragraph(
        "For a pre-trained linear layer with weight matrix W₀ ∈ ℝ<sup>d×k</sup>, full fine-tuning updates the weights via W = W₀ + ΔW. LoRA parameterizes ΔW with low-rank decomposition matrices B ∈ ℝ<sup>d×r</sup> and A ∈ ℝ<sup>r×k</sup>, where rank r ≪ min(d, k):",
        body_style,
    ))
    story.append(Paragraph("h = W₀x + ΔW x = W₀x + (α / r) B A x", formula_style))
    story.append(Paragraph(
        "<b>Key Implementation Mechanisms:</b>",
        body_style,
    ))
    story.append(Paragraph(
        "• <b>Weight Freezing:</b> The pre-trained base weight W₀ is frozen (<code>requires_grad = False</code>) throughout training.",
        bullet_style,
    ))
    story.append(Paragraph(
        "• <b>Initialization:</b> Matrix A is initialized from a Gaussian distribution A ~ 𝒩(0, σ²), while matrix B is initialized to zero (B = 0). Thus, ΔW = BA = 0 at the start of training, preserving the exact pre-trained representations prior to adaptation.",
        bullet_style,
    ))
    story.append(Paragraph(
        "• <b>Constant Scaling (α / r):</b> Scaling the low-rank output by α / r allows the rank r to be varied during ablation without needing to retune the learning rate or optimizer hyperparameters.",
        bullet_style,
    ))
    story.append(Paragraph(
        "• <b>Zero-Latency Weight Merging:</b> In deployment, the low-rank delta is merged into W₀: <b>W = W₀ + (α / r) BA</b>. The inference pass then executes via standard matrix multiplication, completely eliminating sequential adapter latency overhead.",
        bullet_style,
    ))
    story.append(Paragraph(
        "• <b>Model Integration:</b> In our custom integration helper, all 12 transformer encoder layers in <code>RoBERTa-base</code> have their self-attention Query (Wq) and Value (Wv) projections replaced with custom <code>LoRALinear</code> modules (24 modules total). All other backbone weights remain frozen, and the sequence classification head is trained alongside LoRA.",
        bullet_style,
    ))

    # -------------------------------------------------------------
    # 3. What is Different from the Paper Implementation
    # -------------------------------------------------------------
    story.append(Paragraph("3. Differences from the Original Paper (Hu et al., ICLR 2022)", h1_style))
    story.append(Paragraph(
        "While following the mathematical formulation of the paper, our project adapts the scope for a reproducible from-scratch study on modern consumer hardware:",
        body_style,
    ))

    diff_table_data = [
        [
            Paragraph("Dimension", th_style),
            Paragraph("Original Paper (Hu et al., 2022)", th_style),
            Paragraph("Our Project Implementation", th_style),
        ],
        [
            Paragraph("<b>Implementation</b>", td_left),
            Paragraph("Microsoft <code>loralib</code> package", td_left),
            Paragraph("<b>Custom from-scratch PyTorch</b> (LoRALinear, merge/unmerge, SVD metrics)", td_left),
        ],
        [
            Paragraph("<b>Model Scope</b>", td_left),
            Paragraph("RoBERTa (base/large), DeBERTa XXL, GPT-2, GPT-3 175B", td_left),
            Paragraph("<b>RoBERTa-base (125M parameters)</b>", td_left),
        ],
        [
            Paragraph("<b>Downstream Tasks</b>", td_left),
            Paragraph("Full GLUE (8 tasks), NLG (E2E, WebNLG, DART), WikiSQL", td_left),
            Paragraph("<b>GLUE Subsets: MRPC</b> (paraphrase) & <b>SST-2</b> (sentiment)", td_left),
        ],
        [
            Paragraph("<b>MRPC Initialization</b>", td_left),
            Paragraph("Two-stage transfer: initialized from best MNLI checkpoint", td_left),
            Paragraph("<b>Direct downstream fine-tuning</b> from pre-trained weights", td_left),
        ],
        [
            Paragraph("<b>Baselines</b>", td_left),
            Paragraph("BitFit, AdapterH, AdapterL, AdapterDrop, PreLayer, PreEmbed", td_left),
            Paragraph("Direct comparison against standard <b>Full Fine-Tuning (FT)</b>", td_left),
        ],
        [
            Paragraph("<b>Hardware</b>", td_left),
            Paragraph("Enterprise Tesla V100 (16/32GB) & Quadro RTX 8000 clusters", td_left),
            Paragraph("<b>Single NVIDIA GeForce RTX 5060 Laptop GPU (8GB)</b>", td_left),
        ],
        [
            Paragraph("<b>Subspace Analysis</b>", td_left),
            Paragraph("SVD Grassmann similarity on 96-layer GPT-3 (r=8 vs r=64)", td_left),
            Paragraph("SVD Grassmann similarity on RoBERTa-base across <b>r in {1, 2, 4, 8, 16}</b>", td_left),
        ],
    ]

    t_diff = Table(diff_table_data, colWidths=[1.1 * inch, 2.8 * inch, 2.9 * inch])
    t_diff.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), primary),
        ("ALIGN", (0, 0), (-1, -1), "LEFT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.5, border_c),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, bg_light]),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(t_diff)
    story.append(Spacer(1, 10))

    # -------------------------------------------------------------
    # 4. Experimental Setup & Hardware
    # -------------------------------------------------------------
    story.append(Paragraph("4. Experimental Setup", h1_style))
    story.append(Paragraph(
        "• <b>Base Model:</b> <code>roberta-base</code> (124.6M base parameters, hidden size d = 768, 12 layers, 12 attention heads).<br/>"
        "• <b>Hardware:</b> NVIDIA GeForce RTX 5060 Laptop GPU, 8GB GDDR6 VRAM, PyTorch 2.11 with CUDA 12.8.<br/>"
        "• <b>Datasets:</b> GLUE MRPC (3,668 train / 408 validation pairs) and GLUE SST-2 (67,349 train / 872 validation sentences).<br/>"
        "• <b>Optimization:</b> AdamW optimizer with linear learning rate warmup (warmup ratio = 0.06), weight decay = 0.01.<br/>"
        "• <b>Hyperparameters:</b> Full FT: lr = 2e-5, batch size = 16. LoRA: lr = 4e-4, batch size = 16, α = 8.",
        body_style,
    ))

    # -------------------------------------------------------------
    # 5. Empirical Results & Discussion
    # -------------------------------------------------------------
    story.append(Paragraph("5. Empirical Results & Discussion", h1_style))
    story.append(Paragraph("5.1 Baseline Full Fine-Tuning vs. LoRA", h2_style))
    story.append(Paragraph(
        "We evaluated full fine-tuning against LoRA (r=8 and r=16) on the GLUE MRPC paraphrase detection task. Our empirical results are summarized in Table 1 below:",
        body_style,
    ))

    results_table_data = [
        [
            Paragraph("Metric", th_style),
            Paragraph("Full Fine-Tuning", th_style),
            Paragraph("LoRA (r=8, α=8)", th_style),
            Paragraph("LoRA (r=16, α=8)", th_style),
            Paragraph("LoRA Advantage", th_style),
        ],
        [
            Paragraph("<b>Trainable Params</b>", td_left),
            Paragraph("124,647,170 (100%)", td_style),
            Paragraph("887,042 (0.71%)", td_style),
            Paragraph("1,181,954 (0.94%)", td_style),
            Paragraph("<b>99.06% parameter reduction</b>", td_style),
        ],
        [
            Paragraph("<b>Val Accuracy</b>", td_left),
            Paragraph("<b>89.46%</b>", td_style),
            Paragraph("85.29%", td_style),
            Paragraph("<b>87.99%</b>", td_style),
            Paragraph("Within 1.47% of Full FT", td_style),
        ],
        [
            Paragraph("<b>Val F1 Score</b>", td_left),
            Paragraph("<b>92.50%</b>", td_style),
            Paragraph("89.80%", td_style),
            Paragraph("<b>91.27%</b>", td_style),
            Paragraph("Near parity with Full FT", td_style),
        ],
        [
            Paragraph("<b>Peak VRAM</b>", td_left),
            Paragraph("~3,800 MB", td_style),
            Paragraph("<b>1,238 MB</b>", td_style),
            Paragraph("<b>1,258 MB</b>", td_style),
            Paragraph("<b>~3× lower VRAM footprint</b>", td_style),
        ],
        [
            Paragraph("<b>Avg Epoch Time</b>", td_left),
            Paragraph("29.3 s", td_style),
            Paragraph("<b>17.0 s</b>", td_style),
            Paragraph("<b>17.1 s</b>", td_style),
            Paragraph("<b>1.7× training speedup</b>", td_style),
        ],
        [
            Paragraph("<b>Total Time (5 ep)</b>", td_left),
            Paragraph("156.2 s", td_style),
            Paragraph("<b>85.9 s</b>", td_style),
            Paragraph("<b>85.4 s</b>", td_style),
            Paragraph("45.3% reduction in time", td_style),
        ],
        [
            Paragraph("<b>Checkpoint Size</b>", td_left),
            Paragraph("498.7 MB", td_style),
            Paragraph("<b>3.5 MB</b>", td_style),
            Paragraph("<b>4.7 MB</b>", td_style),
            Paragraph("<b>~140× smaller checkpoint</b>", td_style),
        ],
    ]

    t_res = Table(results_table_data, colWidths=[1.3 * inch, 1.4 * inch, 1.3 * inch, 1.3 * inch, 1.5 * inch])
    t_res.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), primary),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.5, border_c),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, bg_light]),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(t_res)
    story.append(Spacer(1, 6))

    # Add Figure: Learning Curves
    p_full = os.path.join(RESULTS_DIR, "mrpc_full_rfull_curves.png")
    p_lora = os.path.join(RESULTS_DIR, "mrpc_lora_r8_curves.png")
    if os.path.exists(p_full) and os.path.exists(p_lora):
        curves_table = [
            [
                Image(p_full, width=3.3 * inch, height=1.65 * inch),
                Image(p_lora, width=3.3 * inch, height=1.65 * inch),
            ],
            [
                Paragraph("Figure 1a: Full Fine-Tuning Loss & Accuracy Curves", caption_style),
                Paragraph("Figure 1b: LoRA (r=8) Loss & Accuracy Curves", caption_style),
            ]
        ]
        t_curves = Table(curves_table, colWidths=[3.4 * inch, 3.4 * inch])
        t_curves.setStyle(TableStyle([
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
            ("TOPPADDING", (0, 0), (-1, -1), 0),
        ]))
        story.append(KeepTogether(t_curves))

    story.append(Spacer(1, 6))

    # -------------------------------------------------------------
    # 5.2 Inference Latency Benchmarks
    # -------------------------------------------------------------
    story.append(Paragraph("5.2 Single-Batch Inference Latency Benchmarks", h2_style))
    story.append(Paragraph(
        "To test the zero-latency claim of weight merging, we benchmarked single-batch inference (batch size = 1) across sequence lengths 64, 128, and 256 over 100 trials with 20 warmup runs:",
        body_style,
    ))

    lat_table_data = [
        [
            Paragraph("Sequence Length", th_style),
            Paragraph("Base RoBERTa (ms)", th_style),
            Paragraph("LoRA Unmerged (ms)", th_style),
            Paragraph("Unmerged Overhead", th_style),
            Paragraph("LoRA Merged (ms)", th_style),
            Paragraph("Merged Overhead", th_style),
        ],
        [
            Paragraph("64", td_style),
            Paragraph("7.78 ms", td_style),
            Paragraph("10.65 ms", td_style),
            Paragraph("<font color='#C53030'><b>+36.9%</b></font>", td_style),
            Paragraph("7.67 ms", td_style),
            Paragraph("<font color='#2F855A'><b>-1.4% (Zero)</b></font>", td_style),
        ],
        [
            Paragraph("128", td_style),
            Paragraph("7.48 ms", td_style),
            Paragraph("10.78 ms", td_style),
            Paragraph("<font color='#C53030'><b>+44.0%</b></font>", td_style),
            Paragraph("7.39 ms", td_style),
            Paragraph("<font color='#2F855A'><b>-1.2% (Zero)</b></font>", td_style),
        ],
        [
            Paragraph("256", td_style),
            Paragraph("11.26 ms", td_style),
            Paragraph("13.04 ms", td_style),
            Paragraph("<font color='#C53030'><b>+15.8%</b></font>", td_style),
            Paragraph("10.68 ms", td_style),
            Paragraph("<font color='#2F855A'><b>-5.1% (Zero)</b></font>", td_style),
        ],
    ]

    t_lat = Table(lat_table_data, colWidths=[1.1 * inch, 1.1 * inch, 1.2 * inch, 1.1 * inch, 1.1 * inch, 1.2 * inch])
    t_lat.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), primary),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.5, border_c),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, bg_light]),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(t_lat)
    story.append(Spacer(1, 6))

    # Add Figure: Latency Benchmark
    p_lat = os.path.join(RESULTS_DIR, "latency_benchmark_plot.png")
    if os.path.exists(p_lat):
        lat_fig_table = [
            [Image(p_lat, width=5.2 * inch, height=2.3 * inch)],
            [Paragraph("Figure 2: Single-Batch Inference Latency Comparison (Verifying Zero Added Overhead for Merged LoRA)", caption_style)],
        ]
        t_lat_fig = Table(lat_fig_table, colWidths=[6.8 * inch])
        t_lat_fig.setStyle(TableStyle([
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
            ("TOPPADDING", (0, 0), (-1, -1), 0),
        ]))
        story.append(KeepTogether(t_lat_fig))

    story.append(Spacer(1, 6))

    # -------------------------------------------------------------
    # 5.3 Rank Ablation Sweep
    # -------------------------------------------------------------
    story.append(Paragraph("5.3 Rank Ablation Sweep across r in {1, 2, 4, 8, 16}", h2_style))
    story.append(Paragraph(
        "We swept the LoRA rank r while holding α = 8 constant. As shown in Table 3 and Figure 3, task performance scales monotonically with rank before stabilizing around r = 16:",
        body_style,
    ))

    ablation_table_data = [
        [
            Paragraph("Rank (r)", th_style),
            Paragraph("Trainable Params", th_style),
            Paragraph("Trainable %", th_style),
            Paragraph("Best Val Acc (%)", th_style),
            Paragraph("Peak VRAM (MB)", th_style),
            Paragraph("Total Time (s)", th_style),
        ],
        [
            Paragraph("r = 1", td_style),
            Paragraph("628,994", td_style),
            Paragraph("0.504%", td_style),
            Paragraph("68.38%", td_style),
            Paragraph("1,245.2 MB", td_style),
            Paragraph("84.3 s", td_style),
        ],
        [
            Paragraph("r = 2", td_style),
            Paragraph("665,858", td_style),
            Paragraph("0.534%", td_style),
            Paragraph("68.38%", td_style),
            Paragraph("1,243.7 MB", td_style),
            Paragraph("85.1 s", td_style),
        ],
        [
            Paragraph("r = 4", td_style),
            Paragraph("739,586", td_style),
            Paragraph("0.593%", td_style),
            Paragraph("77.21%", td_style),
            Paragraph("1,245.8 MB", td_style),
            Paragraph("85.0 s", td_style),
        ],
        [
            Paragraph("r = 8", td_style),
            Paragraph("887,042", td_style),
            Paragraph("0.710%", td_style),
            Paragraph("85.29%", td_style),
            Paragraph("1,248.6 MB", td_style),
            Paragraph("86.1 s", td_style),
        ],
        [
            Paragraph("<b>r = 16</b>", td_style),
            Paragraph("<b>1,181,954</b>", td_style),
            Paragraph("<b>0.944%</b>", td_style),
            Paragraph("<b>87.99%</b>", td_style),
            Paragraph("1,257.6 MB", td_style),
            Paragraph("85.4 s", td_style),
        ],
    ]

    t_abl = Table(ablation_table_data, colWidths=[0.9 * inch, 1.2 * inch, 1.0 * inch, 1.2 * inch, 1.2 * inch, 1.3 * inch])
    t_abl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), primary),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.5, border_c),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, bg_light]),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(t_abl)
    story.append(Spacer(1, 6))

    p_abl = os.path.join(RESULTS_DIR, "mrpc_rank_ablation_plot.png")
    if os.path.exists(p_abl):
        abl_fig_table = [
            [Image(p_abl, width=5.0 * inch, height=2.4 * inch)],
            [Paragraph("Figure 3: Accuracy and Trainable Parameter Scaling across LoRA Ranks r in {1, 2, 4, 8, 16}", caption_style)],
        ]
        t_abl_fig = Table(abl_fig_table, colWidths=[6.8 * inch])
        t_abl_fig.setStyle(TableStyle([
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
            ("TOPPADDING", (0, 0), (-1, -1), 0),
        ]))
        story.append(KeepTogether(t_abl_fig))

    story.append(Spacer(1, 6))

    # -------------------------------------------------------------
    # 5.4 SST-2 Scaling
    # -------------------------------------------------------------
    story.append(Paragraph("5.4 Scaling to Large Datasets: SST-2 Sentiment Analysis", h2_style))
    story.append(Paragraph(
        "To test generalization on a larger dataset, we fine-tuned RoBERTa-base with LoRA (r=8, α=8) on GLUE SST-2 (67,349 training sentences). In only 3 epochs, the model achieved <b>93.69% validation accuracy</b> (training loss: 0.1919, val loss: 0.2460) while consuming <b>under 1 GB VRAM (967.8 MB)</b> and updating only 0.71% of parameters. This closely matches the original paper's reported RoBERTa-base LoRA benchmark (95.1% after 60 epochs).",
        body_style,
    ))

    p_sst2 = os.path.join(RESULTS_DIR, "sst2_lora_r8_curves.png")
    if os.path.exists(p_sst2):
        sst2_fig_table = [
            [Image(p_sst2, width=5.0 * inch, height=2.0 * inch)],
            [Paragraph("Figure 4: SST-2 Sentiment Classification Training & Validation Curves (93.69% Accuracy)", caption_style)],
        ]
        t_sst2_fig = Table(sst2_fig_table, colWidths=[6.8 * inch])
        t_sst2_fig.setStyle(TableStyle([
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
            ("TOPPADDING", (0, 0), (-1, -1), 0),
        ]))
        story.append(KeepTogether(t_sst2_fig))

    story.append(Spacer(1, 6))

    # -------------------------------------------------------------
    # 6. SVD Grassmann Subspace Similarity Analysis
    # -------------------------------------------------------------
    story.append(Paragraph("6. Mathematical Subspace Analysis (SVD & Grassmann Similarity)", h1_style))
    story.append(Paragraph(
        "Following Section 7.2 of Hu et al., we performed Singular Value Decomposition on the learned LoRA adaptation matrices to test whether different ranks learn overlapping intrinsic subspaces or disparate representations.",
        body_style,
    ))
    story.append(Paragraph(
        "Given learned adapter matrices A<sub>r=8</sub> and A<sub>r=16</sub>, we extract their right-singular unitary matrices V<sub>A<sub>r=8</sub></sub> and V<sub>A<sub>r=16</sub></sub> and compute the normalized Grassmann subspace similarity:",
        body_style,
    ))
    story.append(Paragraph("φ(A_{r=8}, A_{r=16}, i, j) = ||V_{A_{r=8}}^{i T} V_{A_{r=16}}^j||_F^2 / min(i, j) ∈ [0, 1]", formula_style))
    story.append(Paragraph(
        "Where φ = 1 represents identical subspace column spans, and φ = 0 represents complete orthogonal separation.",
        body_style,
    ))

    p_svd_q = os.path.join(RESULTS_DIR, "subspace_plots", "subspace_sim_query_r8_vs_r16.png")
    p_svd_v = os.path.join(RESULTS_DIR, "subspace_plots", "subspace_sim_value_r8_vs_r16.png")
    p_svd_rnd = os.path.join(RESULTS_DIR, "subspace_plots", "subspace_sim_random_gaussian_baseline.png")

    if os.path.exists(p_svd_q) and os.path.exists(p_svd_v) and os.path.exists(p_svd_rnd):
        svd_table = [
            [
                Image(p_svd_q, width=2.2 * inch, height=2.0 * inch),
                Image(p_svd_v, width=2.2 * inch, height=2.0 * inch),
                Image(p_svd_rnd, width=2.2 * inch, height=2.0 * inch),
            ],
            [
                Paragraph("Figure 5a: Wq Projection (r=8 vs r=16)", caption_style),
                Paragraph("Figure 5b: Wv Projection (r=8 vs r=16)", caption_style),
                Paragraph("Figure 5c: Random Gaussian Baseline", caption_style),
            ]
        ]
        t_svd = Table(svd_table, colWidths=[2.3 * inch, 2.3 * inch, 2.3 * inch])
        t_svd.setStyle(TableStyle([
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
            ("TOPPADDING", (0, 0), (-1, -1), 0),
        ]))
        story.append(KeepTogether(t_svd))

    story.append(Paragraph(
        "<b>Subspace Analysis Findings:</b><br/>"
        "1. <b>Dominant Subspace Overlap:</b> For both Query and Value projections, the top singular vector directions exhibit high normalized similarity (φ > 0.5). This demonstrates that the core adaptation direction learned at r = 8 is preserved inside r = 16.<br/>"
        "2. <b>Noise in Higher Dimensions:</b> For higher-order singular vectors (i, j > 4), subspace similarity drops sharply toward zero. This confirms the paper's thesis: increasing r does not discover additional meaningful task subspaces; instead, higher ranks primarily model training noise.<br/>"
        "3. <b>Gaussian Baseline Contrast:</b> Two random Gaussian matrices yield φ ≈ 0.0 across all coordinates (Figure 5c), verifying that the observed alignment in our trained adapters is mathematically significant.",
        body_style,
    ))

    # -------------------------------------------------------------
    # 7. Live Unseen-Input Inference & Validation Error Analysis
    # -------------------------------------------------------------
    story.append(Paragraph("7. Live Unseen-Input Inference & Error Analysis", h1_style))
    story.append(Paragraph(
        "To validate end-to-end deployment outside the training/validation splits, we built an interactive inference and error-analysis pipeline (<code>scripts/demo_inference.py</code>) that loads our lightweight LoRA checkpoints (4.53 MB for MRPC r=16; 3.40 MB for SST-2 r=8), runs Byte-Level BPE tokenization, computes predictions, and numerically verifies weight-merging equivalence.",
        body_style,
    ))

    story.append(Paragraph("7.1 Unseen-Input Inference & Weight-Merge Verification", h2_style))
    unseen_table_data = [
        [
            Paragraph("Task", th_style),
            Paragraph("Unseen Input Sample", th_style),
            Paragraph("Prediction & Confidence", th_style),
            Paragraph("Merge Diff (max |Δlogits|)", th_style),
        ],
        [
            Paragraph("<b>MRPC</b><br/>(r=16)", td_style),
            Paragraph("S1: <i>The central bank raised interest rates by half a percentage point today.</i><br/>S2: <i>Interest rates were increased by 0.5% by the central bank earlier today.</i>", td_left),
            Paragraph("<font color='#2F855A'><b>Paraphrase (1)</b></font><br/>86.37%", td_style),
            Paragraph("2.09e-06<br/>(Exact Match)", td_style),
        ],
        [
            Paragraph("<b>MRPC</b><br/>(r=16)", td_style),
            Paragraph("S1: <i>Researchers discovered a new species of frog in the Amazon rainforest.</i><br/>S2: <i>Deforestation in South America has slowed down over the past decade.</i>", td_left),
            Paragraph("<font color='#2B6CB0'><b>Not Paraphrase (0)</b></font><br/>99.44%", td_style),
            Paragraph("2.38e-07<br/>(Exact Match)", td_style),
        ],
        [
            Paragraph("<b>SST-2</b><br/>(r=8)", td_style),
            Paragraph("<i>The cinematography was breathtaking and the performances felt deeply authentic.</i>", td_left),
            Paragraph("<font color='#2F855A'><b>Positive (1)</b></font><br/>99.86%", td_style),
            Paragraph("0.00e+00<br/>(Exact Match)", td_style),
        ],
        [
            Paragraph("<b>SST-2</b><br/>(r=8)", td_style),
            Paragraph("<i>An excruciatingly dull plot that wastes a talented cast for two full hours.</i>", td_left),
            Paragraph("<font color='#C53030'><b>Negative (0)</b></font><br/>99.73%", td_style),
            Paragraph("2.38e-07<br/>(Exact Match)", td_style),
        ],
    ]
    t_unseen = Table(unseen_table_data, colWidths=[0.8 * inch, 3.5 * inch, 1.3 * inch, 1.2 * inch])
    t_unseen.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), primary),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.5, border_c),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, bg_light]),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(t_unseen)
    story.append(Spacer(1, 6))

    story.append(Paragraph("7.2 Validation Confusion Matrices & Error Analysis", h2_style))
    cm_table_data = [
        [
            Paragraph("Task & Checkpoint", th_style),
            Paragraph("Val Samples", th_style),
            Paragraph("Accuracy / F1", th_style),
            Paragraph("TN", th_style),
            Paragraph("FP", th_style),
            Paragraph("FN", th_style),
            Paragraph("TP", th_style),
            Paragraph("Total Errors", th_style),
        ],
        [
            Paragraph("<b>MRPC</b> (LoRA r=16)", td_left),
            Paragraph("408", td_style),
            Paragraph("87.99% / 91.27%", td_style),
            Paragraph("103", td_style),
            Paragraph("26", td_style),
            Paragraph("23", td_style),
            Paragraph("256", td_style),
            Paragraph("49 / 408", td_style),
        ],
        [
            Paragraph("<b>SST-2</b> (LoRA r=8)", td_left),
            Paragraph("872", td_style),
            Paragraph("93.69% / —", td_style),
            Paragraph("399", td_style),
            Paragraph("29", td_style),
            Paragraph("26", td_style),
            Paragraph("418", td_style),
            Paragraph("55 / 872", td_style),
        ],
    ]
    t_cm = Table(cm_table_data, colWidths=[1.4 * inch, 0.8 * inch, 1.2 * inch, 0.6 * inch, 0.6 * inch, 0.6 * inch, 0.6 * inch, 1.0 * inch])
    t_cm.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), primary),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.5, border_c),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, bg_light]),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(t_cm)
    story.append(Spacer(1, 5))

    story.append(Paragraph(
        "<b>Key Failure Modes Identified from Misclassified Validation Examples:</b><br/>"
        "• <b>MRPC False Positives (Asymmetric Entailment & High Lexical Overlap):</b> For example (Val #76), <i>\"McCabe said he was considered a witness, not a suspect.\"</i> vs. <i>\"'He is not considered a suspect,' McCabe said.\"</i> (True: 0, Pred: 1 at 99.42%). Because both sentences share near-identical wording, the model is misled by lexical overlap even though one sentence omits a key fact (<i>\"considered a witness\"</i>), violating MRPC's strict bidirectional equivalence criterion.<br/>"
        "• <b>MRPC False Negatives (Extra Clause / Length Asymmetry):</b> In Val #289, Sentence 2 appends <i>\"... It was mostly a monologue.\"</i> to an otherwise identical quote (True: 1, Pred: 0 at 98.95%), causing the model to conservatively predict Not Paraphrase.<br/>"
        "• <b>SST-2 False Positives (Sarcasm & Late-Sentence Polarity Reversal):</b> In Val #862, <i>\"it's inoffensive, cheerful, built to inspire ... remarkable camerawork and awesome scenery, it's about as exciting as a sunburn.\"</i> (True: 0, Pred: 1 at 99.81%). Positive descriptors dominate the first 80% of the sentence and outweigh the sarcastic punchline at the end. Other errors (e.g., Val #95, #791) stem from mixed-sentiment reviews or noisy benchmark labels.",
        body_style,
    ))

    # -------------------------------------------------------------
    # 8. Conclusion & References
    # -------------------------------------------------------------
    story.append(Paragraph("8. Conclusion", h1_style))
    story.append(Paragraph(
        "In this project, we successfully built and verified a from-scratch PyTorch implementation of LoRA on <code>RoBERTa-base</code>. Our empirical findings corroborate the core claims of Hu et al. (ICLR 2022):<br/>"
        "• <b>Extreme Parameter Efficiency:</b> LoRA achieves competitive downstream accuracy (87.99% on MRPC, 93.69% on SST-2) while training less than 1% of the model parameters.<br/>"
        "• <b>Hardware Accessibility:</b> LoRA reduces training VRAM by ~3x (down to ~1.2 GB) and cuts wall-clock training time by ~45% on an 8GB RTX 5060 GPU.<br/>"
        "• <b>Zero Deployment Overhead:</b> Merging weights eliminates all auxiliary computation pathways, achieving 0.0% inference latency overhead.<br/>"
        "• <b>Low Intrinsic Dimension:</b> Grassmann SVD analysis proves that downstream weight updates share an intrinsically low-rank subspace.",
        body_style,
    ))

    story.append(Spacer(1, 6))
    story.append(Paragraph("References", h1_style))
    story.append(Paragraph(
        "[1] Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen. <i>LoRA: Low-Rank Adaptation of Large Language Models</i>. ICLR 2022.<br/>"
        "[2] Yinhan Liu, Myle Ott, Naman Goyal, Jingfei Du, Mandar Joshi, Danqi Chen, Omer Levy, Mike Lewis, Luke Zettlemoyer, Veselin Stoyanov. <i>RoBERTa: A Robustly Optimized BERT Pretraining Approach</i>. arXiv:1907.11692, 2019.<br/>"
        "[3] Alex Wang, Amanpreet Singh, Julian Michael, Felix Hill, Omer Levy, Samuel R. Bowman. <i>GLUE: A Multi-Task Benchmark and Analysis Platform for Natural Language Understanding</i>. ICLR 2019.<br/>"
        "[4] Neil Houlsby, Andrei Giurgiu, Stanislaw Jastrzebski, Bruna Morrone, Quentin de Laroussilhe, Andrea Gesmundo, Mona Attariyan, Sylvain Gelly. <i>Parameter-Efficient Transfer Learning for NLP</i>. ICML 2019.<br/>"
        "[5] Xiang Lisa Li, Percy Liang. <i>Prefix-Tuning: Optimizing Continuous Prompts for Generation</i>. ACL 2021.",
        body_style,
    ))

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"[PDF Generation] Successfully generated report at: {OUTPUT_PDF}")


if __name__ == "__main__":
    create_report()
