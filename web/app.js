/* Multinex Studio — Interactive Apple-grade Web Application
   Features: 60 FPS Client-Side Retinex Blending, Zoom, 8x TTA, One-Click PyTorch Inspector,
   and Full Bilingual Support (English LTR + Egyptian Arabic RTL). */

(() => {
  "use strict";

  const I18N = {
    en: {
      langBtn: "عربي",
      tab_studio: "Studio",
      tab_priors: "Priors & Retinex",
      tab_baselines: "Baselines",
      tab_benchmarks: "Benchmarks",
      zoom_fit: "Fit",
      btn_hold_original: "Hold Original",
      btn_open_photo: "Open Photo",
      btn_export_png: "Export PNG",
      label_original: "Original",
      loading_retinex: "Running Multi-Prior Retinex…",
      drop_title: "Drop low-light photo to enhance",
      drop_sub: "PNG, JPEG, or WebP · processed locally",
      panel_model: "Model & Runtime",
      label_checkpoint: "Checkpoint",
      label_engine: "Execution Engine",
      label_strength: "Retinex Strength",
      label_tta: "8× Self-Ensemble (TTA)",
      sub_tta: "Dihedral flip/rotation fusion (+PSNR)",
      cell_latency: "Latency",
      cell_resolution: "Resolution",
      cell_mode: "Mode",
      panel_histogram: "Luminance & RGB Histogram",
      legend_before: "Before",
      legend_after: "After",
      panel_telemetry: "Quality Telemetry",
      ref_full: "Full-Reference (GT)",
      ref_none: "No-Reference",
      m_gain: "Luminance Gain",
      m_entropy: "Entropy (bits)",
      m_loe: "LOE (↓ natural)",
      m_color: "Colorfulness",
      m_psnr: "PSNR (↑ dB)",
      m_ssim: "SSIM (↑)",
      m_de: "ΔE2000 (↓)",
      m_niqe: "NIQE (↓ natural)",
      m_clipped: "Clipped Highlights",
      priors_title: "Multi-Prior Retinex Decomposition",
      priors_sub:
        "Live tensor inspection of the CVPR 2026 dual-branch pipeline: analytic illumination & chrominance stacks, 7×7 prior-guided spatial attention masks, and multiplicative residual fusion <code>Î = I + Ĉ ⊙ L̂</code>.",
      trace_notice_title: "Intermediate tensor inspection requires PyTorch CPU (single-pass)",
      trace_notice_body:
        "ONNX Runtime and 8× TTA return only the fused output for speed. Switch to PyTorch to reveal all 14 live maps.",
      btn_switch_pytorch: "Switch to PyTorch & Inspect",
      btn_switching: "Switching to PyTorch…",
      trace_h1: "1 · Analytic Illumination Prior Stack (K<sub>L</sub> = 4)",
      trace_m1: "Zero-parameter closed-form luminance representations",
      trace_h2: "2 · Analytic Chrominance Prior Stack (K<sub>C</sub> = 5)",
      trace_m2: "BT.601 YCbCr (Cb, Cr) · Illumination-invariant (r, g) · HSV Saturation (S)",
      trace_h3: "3 · Prior-Guided Attention & Retinex Residual Fusion",
      trace_m3: "7×7 depthwise attention gates → L̂, Ĉ heads → Additive residual Δ = Ĉ ⊙ L̂",
      baselines_title: "Classical Baselines Comparison",
      baselines_sub:
        "Live side-by-side evaluation of Multinex (CVPR 2026) against canonical image processing algorithms (LAB CLAHE, Multi-Scale Retinex MSRCR, LIME Guided Illumination, and Adaptive Gamma) on the active image.",
      btn_run_baselines: "Run Live Comparison",
      btn_comparing: "Comparing 5 Methods…",
      paper_method: "Paper Method",
      ref_scene: "Reference Scene",
      bench_title: "Engineering Benchmarks & Ablation",
      bench_sub:
        "Reproducible evaluation across official LOL-v1 paired camera scenes, ONNX Runtime CPU acceleration & parity, and Google Colab NVIDIA Tesla T4 GPU trained ablations.",
      bench_comp_title: "Comparative Image Quality Benchmark",
      th_method: "Method",
      th_params: "Params",
      th_entropy: "Entropy ↑",
      th_latency: "CPU Latency",
      bench_onnx_title: "ONNX Runtime Acceleration & Parity",
      bench_abl_title: "Multi-Prior & Attention Ablation",
      bench_abl_sub: "Parameter & Latency Profile (256×256)",
      th_config: "Configuration",
      bench_colab_title: "Google Colab · NVIDIA Tesla T4 GPU Evaluation & Trained Ablation",
      th_colab_t1: "Official LOL-v1 eval15 (GPU)",
      th_colab_abl: "Trained on our485 (30 Ep · FP16)",
      footer_left: "Multinex Studio · Implementing Brateanu et al., CVPR 2026 (arXiv:2604.10359)",
      footer_right: "Tip: Drag the divider or hold <kbd>Space</kbd> to compare Original vs Enhanced",
      status_enhancing: "Enhancing…",
      status_tta: "Running 8× TTA Retinex…",
      params_suffix: "params",
      speedup_suffix: "speedup",
    },
    ar: {
      langBtn: "EN",
      tab_studio: "الاستوديو",
      tab_priors: "خرائط Retinex والـ Priors",
      tab_baselines: "مقارنة الخوارزميات",
      tab_benchmarks: "نتايج الاختبارات",
      zoom_fit: "ملائم",
      btn_hold_original: "شوف الأصل",
      btn_open_photo: "افتح صورة",
      btn_export_png: "حفظ PNG",
      label_original: "الأصل",
      loading_retinex: "جاري تشغيل Multi-Prior Retinex…",
      drop_title: "اسحب وحط أي صورة مظلمة هنا عشان نوضحها",
      drop_sub: "PNG أو JPEG أو WebP · المعالجة بتتم محلياً على جهازك",
      panel_model: "الموديل ومحرك التشغيل",
      label_checkpoint: "النسخة والأوزان",
      label_engine: "محرك التشغيل",
      label_strength: "قوة تحسين Retinex",
      label_tta: "دمج 8× Self-Ensemble (TTA)",
      sub_tta: "بيدمج 8 اتجاهات للصورة لأعلى PSNR",
      cell_latency: "السرعة",
      cell_resolution: "الدقة",
      cell_mode: "الوضع",
      panel_histogram: "توزيع الإضاءة والألوان (Histogram)",
      legend_before: "قبل",
      legend_after: "بعد",
      panel_telemetry: "قياسات الجودة اللحظية",
      ref_full: "مقارنة بالأصل (GT)",
      ref_none: "بدون صورة مرجعية",
      m_gain: "زيادة الإضاءة",
      m_entropy: "ثراء التفاصيل (Entropy)",
      m_loe: "طبيعية الإضاءة LOE ↓",
      m_color: "حيوية الألوان",
      m_psnr: "PSNR (↑ dB)",
      m_ssim: "التشابه البنيوي SSIM ↑",
      m_de: "فرق اللون ΔE2000 ↓",
      m_niqe: "طبيعية الصورة NIQE ↓",
      m_clipped: "المناطق المحروقة",
      priors_title: "تشريح خرائط Multi-Prior Retinex",
      priors_sub:
        "عرض حي للـ 14 خريطة الداخلية في ورقة CVPR 2026: خرائط الإضاءة والألوان التحليلية، أقنعة الانتباه (7×7 Attention)، ودمج الـ Retinex Residual <code>Î = I + Ĉ ⊙ L̂</code>.",
      trace_notice_title: "عرض الخرائط الداخلية محتاج وضع PyTorch CPU (بدون 8× TTA)",
      trace_notice_body:
        "محرك ONNX Runtime أو وضع 8× TTA بيطلعوا الصورة النهائية بس عشان السرعة القصوى. دوس الزرار ده وهنحوّلك تلقائياً ونعرضلك الـ 14 خريطة حالاً.",
      btn_switch_pytorch: "حوّل لـ PyTorch واعرض الـ 14 خريطة",
      btn_switching: "جاري التحويل لـ PyTorch…",
      trace_h1: "1 · خرائط الإضاءة التحليلية (Illumination Priors · K<sub>L</sub> = 4)",
      trace_m1: "معادلات فيزيائية بدون أي بارامترات لقياس الإضاءة من 4 زوايا",
      trace_h2: "2 · خرائط الألوان التحليلية (Chrominance Priors · K<sub>C</sub> = 5)",
      trace_m2: "فصل اللون عن الإضاءة: BT.601 (Cb, Cr) · الإحداثيات اللونية (r, g) · التشبع (S)",
      trace_h3: "3 · أقنعة الانتباه (Attention) ودمج Retinex Residual",
      trace_m3: "بوابات انتباه 7×7 ← توقع الإضاءة L̂ واللون Ĉ ← الإضافة النهائية Δ = Ĉ ⊙ L̂",
      baselines_title: "مقارنة حية مع الخوارزميات الكلاسيكية",
      baselines_sub:
        "مقارنة مباشرة على نفس الصورة بين بحث Multinex (CVPR 2026) وأشهر خوارزميات معالجة الصور الكلاسيكية (CLAHE و MSRCR و LIME و Adaptive Gamma).",
      btn_run_baselines: "شغّل المقارنة دلوقتي",
      btn_comparing: "جاري مقارنة الـ 5 خوارزميات…",
      paper_method: "خوارزمية البحث",
      ref_scene: "الصورة المرجعية الأصلية",
      bench_title: "نتايج الاختبارات ودراسة الـ Ablation",
      bench_sub:
        "قياسات موثّقة على داتاسيت LOL-v1 الرسمية (15 صورة كاميرا حقيقية)، وتسريع ONNX Runtime، ونتايج التدريب الفعلي على Google Colab Tesla T4 GPU.",
      bench_comp_title: "مقارنة جودة الصور على داتاسيت LOL-v1 الرسمية",
      th_method: "الطريقة / الموديل",
      th_params: "البارامترات",
      th_entropy: "Entropy ↑",
      th_latency: "زمن CPU",
      bench_onnx_title: "تسريع ONNX Runtime والتطابق العددي",
      bench_abl_title: "دراسة الـ Multi-Prior والـ Attention (Ablation)",
      bench_abl_sub: "مقارنة عدد البارامترات والسرعة (256×256)",
      th_config: "الإعداد المعماري",
      bench_colab_title: "نتايج Google Colab · NVIDIA Tesla T4 GPU (تقييم + تدريب فعلي)",
      th_colab_t1: "التقييم الرسمي LOL-v1 eval15 (GPU)",
      th_colab_abl: "التدريب الفعلي على our485 (30 Epoch · FP16)",
      footer_left: "Multinex Studio · تطبيق هندسي لورقة Brateanu et al., CVPR 2026 (arXiv:2604.10359)",
      footer_right: "تلميح: اسحب الفاصل يمين وشمال أو دوس مطوّل على <kbd>Space</kbd> لمقارنة الأصل",
      status_enhancing: "جاري تحسين الصورة…",
      status_tta: "جاري تشغيل 8× TTA Retinex…",
      params_suffix: "باراميتر",
      speedup_suffix: "تسريع",
    },
  };

  const PRIOR_EQUATIONS = {
    rec709: { en: "Rec.709 Luma", ar: "إضاءة Rec.709", eq: "0.2126R + 0.7152G + 0.0722B" },
    vmax: { en: "Max-RGB (HSV V)", ar: "أقصى قناة Max-RGB", eq: "max(R, G, B)" },
    lightness: { en: "HSL Lightness", ar: "سطوع HSL Lightness", eq: "0.5 · (max + min)" },
    l2norm: { en: "Spectral L2 Norm", ar: "طاقة الطيف L2 Norm", eq: "√(R² + G² + B² + ε)" },
    mean: { en: "Channel Mean", ar: "متوسط القنوات", eq: "(R + G + B) / 3" },
    ycgco: { en: "YCgCo Luma", ar: "إضاءة YCgCo", eq: "0.25R + 0.50G + 0.25B" },
    Cb: { en: "BT.601 Cb", ar: "لون أزرق BT.601 Cb", eq: "-0.169R - 0.331G + 0.500B" },
    Cr: { en: "BT.601 Cr", ar: "لون أحمر BT.601 Cr", eq: "0.500R - 0.419G - 0.081B" },
    r: { en: "Chromaticity r", ar: "إحداثي لوني r", eq: "R / (R + G + B + ε)" },
    g: { en: "Chromaticity g", ar: "إحداثي لوني g", eq: "G / (R + G + B + ε)" },
    S: { en: "HSV Saturation", ar: "تشبع الألوان S", eq: "(max - min) / max" },
  };

  const state = {
    lang: localStorage.getItem("multinex_lang") || "en",
    activeTab: "studio",
    models: [],
    samples: [],
    selectedModel: "multinex_lolv1",
    selectedBackend: "pytorch",
    selfEnsemble: false,
    strength: 1.0,
    zoom: 1,
    activeSampleId: null,
    uploadedFile: null,
    splitPct: 50,
    isPeeking: false,
    lastResponse: null,
    benchmarksData: null,
    inPixels: null,
    enhPixels: null,
    imgW: 0,
    imgH: 0,
  };

  const t = (key) => (I18N[state.lang] && I18N[state.lang][key]) || I18N.en[key] || key;

  const el = {
    segmented: document.querySelector(".segmented"),
    topProgress: document.getElementById("topProgress"),
    segmentedBtns: Array.from(document.querySelectorAll(".segmented-btn")),
    segmentedThumb: document.getElementById("segmentedThumb"),
    views: {
      studio: document.getElementById("view-studio"),
      priors: document.getElementById("view-priors"),
      baselines: document.getElementById("view-baselines"),
      benchmarks: document.getElementById("view-benchmarks"),
    },
    langToggle: document.getElementById("langToggle"),
    themeToggle: document.getElementById("themeToggle"),
    themeIconSun: document.getElementById("themeIconSun"),
    themeIconMoon: document.getElementById("themeIconMoon"),
    modelSelect: document.getElementById("modelSelect"),
    backendBtns: Array.from(document.querySelectorAll(".mini-seg-btn")),
    zoomBtns: Array.from(document.querySelectorAll(".zoom-btn")),
    stageZoomLayer: document.getElementById("stageZoomLayer"),
    strengthSlider: document.getElementById("strengthSlider"),
    strengthValue: document.getElementById("strengthValue"),
    ttaToggle: document.getElementById("ttaToggle"),
    paramBadge: document.getElementById("paramBadge"),
    compareStage: document.getElementById("compareStage"),
    compareDivider: document.getElementById("compareDivider"),
    imgInput: document.getElementById("imgInput"),
    canvasEnhanced: document.getElementById("canvasEnhanced"),
    enhancedLabel: document.getElementById("enhancedLabel"),
    loadingVeil: document.getElementById("loadingVeil"),
    dropZone: document.getElementById("dropZone"),
    dropVeil: document.getElementById("dropVeil"),
    statusDot: document.getElementById("statusDot"),
    canvasMeta: document.getElementById("canvasMeta"),
    fileInput: document.getElementById("fileInput"),
    peekBtn: document.getElementById("peekBtn"),
    downloadBtn: document.getElementById("downloadBtn"),
    sampleStrip: document.getElementById("sampleStrip"),
    histogramCanvas: document.getElementById("histogramCanvas"),
    metricLatency: document.getElementById("metricLatency"),
    metricResolution: document.getElementById("metricResolution"),
    metricMode: document.getElementById("metricMode"),
    refTag: document.getElementById("refTag"),
    mGain: document.getElementById("mGain"),
    mEntropy: document.getElementById("mEntropy"),
    mLoe: document.getElementById("mLoe"),
    mColor: document.getElementById("mColor"),
    mNiqe: document.getElementById("mNiqe"),
    mClipped: document.getElementById("mClipped"),
    mPsnr: document.getElementById("mPsnr"),
    mSsim: document.getElementById("mSsim"),
    mDe: document.getElementById("mDe"),
    tilePsnr: document.getElementById("tilePsnr"),
    tileSsim: document.getElementById("tileSsim"),
    tileDe: document.getElementById("tileDe"),
    traceNotice: document.getElementById("traceNotice"),
    switchToPytorchBtn: document.getElementById("switchToPytorchBtn"),
    traceContent: document.getElementById("traceContent"),
    illumPriorsGrid: document.getElementById("illumPriorsGrid"),
    chromaPriorsGrid: document.getElementById("chromaPriorsGrid"),
    retinexGrid: document.getElementById("retinexGrid"),
    runBaselinesBtn: document.getElementById("runBaselinesBtn"),
    baselinesGrid: document.getElementById("baselinesGrid"),
    benchDatasetTag: document.getElementById("benchDatasetTag"),
    compBenchTableBody: document.querySelector("#compBenchTable tbody"),
    onnxCards: document.getElementById("onnxCards"),
    ablationTableBody: document.querySelector("#ablationTable tbody"),
    colabGpuPanel: document.getElementById("colabGpuPanel"),
    colabTable1Body: document.querySelector("#colabTable1 tbody"),
    colabAblationBody: document.querySelector("#colabAblationTable tbody"),
    popover: document.getElementById("applePopover"),
    popoverTitle: document.getElementById("popoverTitle"),
    popoverBadge: document.getElementById("popoverBadge"),
    popoverBody: document.getElementById("popoverBody"),
    popoverHint: document.getElementById("popoverHint"),
  };

  /* -------------------- Smart Viewport-Aware Apple Info Popover System -------------------- */
  function initSmartPopovers() {
    const triggers = Array.from(document.querySelectorAll(".info-trigger"));
    triggers.forEach((btn) => {
      btn.innerHTML = INFO_SVG;
    });

    let openBtn = null;
    let openTimer = null;
    let closeTimer = null;
    let warmUntil = 0;

    function positionPopover(anchor) {
      const pop = el.popover;
      const rect = anchor.getBoundingClientRect();
      const popRect = pop.getBoundingClientRect();
      const vw = window.innerWidth;
      const vh = window.innerHeight;
      const gap = 10;

      // Prefer above if space allows, otherwise flip below cleanly
      let top = rect.top - popRect.height - gap;
      if (top < 12) {
        top = rect.bottom + gap;
      }
      if (top + popRect.height > vh - 12) {
        top = Math.max(12, vh - popRect.height - 12);
      }

      // Horizontally center over trigger and clamp strictly inside viewport
      let left = rect.left + rect.width / 2 - popRect.width / 2;
      left = Math.max(12, Math.min(vw - popRect.width - 12, left));

      pop.style.top = `${Math.round(top)}px`;
      pop.style.left = `${Math.round(left)}px`;
    }

    function showFor(btn, instant = false) {
      clearTimeout(closeTimer);
      clearTimeout(openTimer);
      const key = btn.dataset.tip;
      const entry = TIPS[key]?.[state.lang] || TIPS[key]?.en;
      if (!entry) return;

      if (openBtn && openBtn !== btn) {
        openBtn.classList.remove("is-open");
      }
      openBtn = btn;
      btn.classList.add("is-open");

      el.popoverTitle.textContent = entry.title;
      el.popoverBody.textContent = entry.body;

      if (entry.badge) {
        el.popoverBadge.textContent = entry.badge;
        el.popoverBadge.classList.toggle("is-good", Boolean(entry.good));
        el.popoverBadge.hidden = false;
      } else {
        el.popoverBadge.hidden = true;
      }

      if (entry.hint) {
        el.popoverHint.textContent = entry.hint;
        el.popoverHint.hidden = false;
      } else {
        el.popoverHint.hidden = true;
      }

      const isWarm = instant || Date.now() < warmUntil;
      el.popover.classList.toggle("is-instant", isWarm);
      el.popover.hidden = false;
      positionPopover(btn);
      requestAnimationFrame(() => {
        el.popover.classList.add("is-visible");
      });
    }

    function hide(immediate = false) {
      clearTimeout(openTimer);
      clearTimeout(closeTimer);
      if (!openBtn) return;
      const doClose = () => {
        if (openBtn) openBtn.classList.remove("is-open");
        openBtn = null;
        warmUntil = Date.now() + 450; // Warm window: adjacent hovers open instantly!
        el.popover.classList.remove("is-visible");
        el.popover.hidden = true;
      };
      if (immediate) {
        doClose();
      } else {
        closeTimer = setTimeout(doClose, 110);
      }
    }

    let pinnedBtn = null;

    triggers.forEach((btn) => {
      btn.addEventListener("mouseenter", () => {
        if (pinnedBtn && pinnedBtn !== btn) return;
        clearTimeout(closeTimer);
        clearTimeout(openTimer);
        if (openBtn || Date.now() < warmUntil) {
          showFor(btn, true);
        } else {
          openTimer = setTimeout(() => showFor(btn, false), 160);
        }
      });

      btn.addEventListener("mouseleave", () => {
        clearTimeout(openTimer);
        if (pinnedBtn === btn) return;
        hide(false);
      });

      btn.addEventListener("focus", () => {
        if (btn.matches(":focus-visible")) showFor(btn, true);
      });
      btn.addEventListener("blur", () => {
        if (pinnedBtn === btn) pinnedBtn = null;
        hide(true);
      });

      // Touch / click-to-pin toggle (no focus/click double-toggle race)
      btn.addEventListener("click", (e) => {
        e.preventDefault();
        e.stopPropagation();
        if (pinnedBtn === btn) {
          pinnedBtn = null;
          hide(true);
        } else {
          pinnedBtn = btn;
          showFor(btn, true);
        }
      });
    });

    document.addEventListener("click", (e) => {
      if (openBtn && !e.target.closest(".info-trigger")) {
        pinnedBtn = null;
        hide(true);
      }
    });
    window.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        pinnedBtn = null;
        hide(true);
      }
    });
    window.addEventListener("scroll", () => {
      if (openBtn && !el.popover.hidden) positionPopover(openBtn);
    }, { passive: true });
    window.addEventListener("resize", () => hide(true));
  }

  const TIPS = {
    tip_checkpoint: {
      en: {
        title: "Model Checkpoint",
        badge: "45K vs 0.7K",
        body: "Choose between Multinex (44,620 params — sharpest detail & 23.18 dB PSNR) and Multinex-Nano (only 696 params — ultra-fast edge speed).",
        hint: "Tip: Use LOL-v1 for very dark rooms; Universal No-Ref for gentle natural night scenes.",
      },
      ar: {
        title: "اختيار النسخة والأوزان",
        badge: "45K مقابل 0.7K",
        body: "اختار بين Multinex (44.6 ألف باراميتر — أعلى جودة وتفاصيل) أو Multinex-Nano (696 باراميتر بس — سريع جداً للموبايل والأجهزة الخفيفة).",
        hint: "نصيحة: نسخة LOL-v1 ممتازة للصور المظلمة جداً، و Universal No-Ref للصور الليلية الطبيعية الهادية.",
      },
    },
    tip_engine: {
      en: {
        title: "Execution Engine",
        badge: "1.5× faster ONNX",
        body: "PyTorch CPU exposes all 14 internal Retinex & Prior maps. ONNX Runtime compiles the graph for up to 1.5× faster CPU inference with <1e-6 parity.",
        hint: "Tip: Switch to PyTorch when exploring the Priors & Retinex tab.",
      },
      ar: {
        title: "محرك التشغيل",
        badge: "ONNX أسرع 1.5×",
        body: "PyTorch CPU بيديك إمكانية تشوف الـ 14 خريطة الداخلية للبحث. أما ONNX Runtime فبيسرّع التشغيل حتى 1.5× بنفس الدقة الرياضية تماماً.",
        hint: "نصيحة: لو عايز تتفرج على خرائط Retinex الداخلية خليك على PyTorch.",
      },
    },
    tip_strength: {
      en: {
        title: "Retinex Strength (60 FPS)",
        badge: "Zero Latency",
        body: "Smoothly blends between your original dark input (0%), the neural Retinex prediction (100%), and boosted exposure (up to 150%) right in your browser.",
        hint: "Formula: Output = Input + α · (Enhanced − Input) computed live on GPU canvas.",
      },
      ar: {
        title: "قوة تحسين Retinex (لحظي 60 FPS)",
        badge: "بدون انتظار",
        body: "بتتحكم في درجة التفتيح فوراً في المتصفح: 0% يعني الصورة الأصلية، 100% هي نتيجة البحث، ولحد 150% لو الصورة مظلمة بزيادة.",
        hint: "جرّب تحركه يمين وشمال — بيتحدث لحظياً بدون ما يبعت للسيرفر، وبيتحفظ بنفس النسبة لما تدوس حفظ PNG.",
      },
    },
    tip_tta: {
      en: {
        title: "8× Self-Ensemble (TTA)",
        badge: "+PSNR / +SSIM",
        body: "Runs the model across all 8 geometric flips & 90° rotations and averages the result to suppress subtle noise and boost structural fidelity.",
        hint: "Verified on Tesla T4 GPU: lifts Multinex (45K) from 0.8409 to 0.8439 SSIM.",
      },
      ar: {
        title: "دمج 8× Self-Ensemble (TTA)",
        badge: "دقة أعلى",
        body: "بيشغّل الموديل على 8 أوضاع مقلوبة ومدوّرة من صورتك وياخد المتوسط عشان يقلل النويز ويرفع النقاء والتشابه البنيوي (SSIM).",
        hint: "ملحوظة: بياخد وقت أطول 8 مرات بس بيدّي أنضف نتيجة ممكنة للصور النهائية.",
      },
    },
    tip_histogram: {
      en: {
        title: "Luminance & RGB Histogram",
        badge: "Exposure Guide",
        body: "Shows pixel brightness from pure black (left) to pure white (right). Dark photos pile up on the left; good enhancement spreads curves evenly across the center.",
        hint: "Watch the far-right edge: staying clear of it means zero blown-out highlights.",
      },
      ar: {
        title: "توزيع الإضاءة والألوان (Histogram)",
        badge: "دليل الإضاءة",
        body: "بيورّيك توزيع الإضاءة من الأسود (شمال) للأبيض (يمين). الصورة المظلمة (الرمادي) بتبقى متركزة شمال، وبعد Multinex الألوان بتتوزع بشكل طبيعي في النص.",
        hint: "طول ما المنحنى مش خابط في الحافة اليمين، يبقى التفاصيل الفاتحة سليمة ومحترقتش.",
      },
    },
    tip_telemetry: {
      en: {
        title: "Quality Telemetry",
        badge: "Scientific Metrics",
        body: "Objective image processing metrics computed directly on your active image. When a Ground Truth reference exists, full-reference scores unlock automatically.",
        hint: "Hover any ⓘ icon below to learn how to read each metric.",
      },
      ar: {
        title: "قياسات الجودة العلمية",
        badge: "تحليل لحظي",
        body: "أرقام علمية دقيقة بتتقاس تلقائياً على الصورة الناتجة. ولما يكون فيه صورة أصلية مرجعية (زي عينات LOL-v1) بتتفتحلك مقاييس PSNR و SSIM و ΔE2000.",
        hint: "قف على أي علامة ⓘ تحت عشان تعرف كل رقم معناه إيه وإمتى يبقى ممتاز.",
      },
    },
    tip_gain: {
      en: {
        title: "Luminance Gain",
        badge: "Brightness ×",
        body: "Ratio of average brightness after enhancement compared to the dark input (e.g., 4.30× means the scene is 4.3 times brighter).",
        hint: "Balanced low-light recovery typically falls between 2.5× and 6×.",
      },
      ar: {
        title: "زيادة الإضاءة (Luminance Gain)",
        badge: "مضاعفة السطوع",
        body: "بيقولك الصورة بقت أنور بكام ضعف مقارنة بالأصل المظلم (مثلاً 4.30× يعني الإضاءة زادت أكتر من 4 أضعاف).",
        hint: "القيمة المثالية للصور المظلمة عادة بتكون بين 2.5× و 6× حسب شدة الظلام.",
      },
    },
    tip_entropy: {
      en: {
        title: "Shannon Entropy",
        badge: "Higher is better ↑",
        good: true,
        body: "Measures information richness in bits (max 8.0). Higher entropy means hidden textures in shadows were successfully revealed.",
        hint: "Above 6.5–7.2 bits indicates crisp, information-rich tones.",
      },
      ar: {
        title: "ثراء التفاصيل (Shannon Entropy)",
        badge: "أعلى = أحسن ↑",
        good: true,
        body: "بيقيس كمية المعلومات والتفاصيل الظاهرة في الصورة بالـ bits (الحد الأقصى 8). كل ما يزيد معناه إن تفاصيل الضل المستخبية ظهرت بوضوح.",
        hint: "فوق 6.5 لـ 7.2 bits معناه صورة غنية جداً بالتفاصيل والتدرجات.",
      },
    },
    tip_loe: {
      en: {
        title: "Lightness Order Error (LOE)",
        badge: "Lower is better ↓",
        good: true,
        body: "Measures whether natural brightness ordering is preserved (darker regions stay relatively darker than bright light sources).",
        hint: "Lower LOE (< 120) avoids unnatural flat or haloed HDR looks.",
      },
      ar: {
        title: "طبيعية الإضاءة (LOE)",
        badge: "أقل = أحسن ↓",
        good: true,
        body: "بيقيس هل الترتيب الطبيعي للضوء والضل اتحافظ عليه (يعني الأماكن الضلمة نسبياً تفضل أغمق من مصادر النور) بدون شكل صناعي.",
        hint: "كل ما الرقم يقل (مثلاً تحت 120) يبقى شكل الإضاءة طبيعي ومريح للعين.",
      },
    },
    tip_color: {
      en: {
        title: "Perceptual Colorfulness",
        badge: "Richness",
        body: "Hasler–Süsstrunk metric capturing color vibrancy. Low-light photos look grey/dull; healthy enhancement restores natural color saturation.",
        hint: "Around 25–55 usually looks vibrant and lifelike without oversaturation.",
      },
      ar: {
        title: "حيوية الألوان (Colorfulness)",
        badge: "تشبّع طبيعي",
        body: "بيقيس حيوية الألوان في الصورة. الصور المظلمة بتبقى باهتة ورمادية، والتحسين الصح بيرجّع الألوان لحياتها الطبيعية.",
        hint: "القيم بين 25 و 55 بتدي ألوان حية وطبيعية من غير بهتان أو مبالغة.",
      },
    },
    tip_psnr: {
      en: {
        title: "PSNR (Peak Signal-to-Noise Ratio)",
        badge: "Higher is better ↑",
        good: true,
        body: "Standard pixel-level fidelity against the Ground Truth photo in decibels (dB). Every +1 dB is a noticeable jump in accuracy.",
        hint: "Multinex (45K) reaches 23.18 dB on official LOL-v1 eval15.",
      },
      ar: {
        title: "نسبة الإشارة للنويز (PSNR)",
        badge: "أعلى = أحسن ↑",
        good: true,
        body: "أشهر مقياس علمي لدقة الصورة مقارنة بالصورة الأصلية (بالديسيبل dB). كل زيادة +1 dB تعتبر فرق حقيقي في جودة الاستعادة.",
        hint: "فوق 20 dB ممتاز، و Multinex 45K بيوصل لـ 23.18 dB على LOL-v1 الرسمية.",
      },
    },
    tip_ssim: {
      en: {
        title: "SSIM (Structural Similarity)",
        badge: "Closer to 1.0 ↑",
        good: true,
        body: "Measures how closely edges, textures, and contrast match human visual perception of the Ground Truth (range 0.0 to 1.0).",
        hint: "Above 0.80 means crisp structural preservation with minimal noise.",
      },
      ar: {
        title: "التشابه البنيوي (SSIM)",
        badge: "أقرب لـ 1.0 ↑",
        good: true,
        body: "بيقيس مدى تطابق الحواف والتفاصيل والتباين مع رؤية العين البشرية للصورة الأصلية (من 0 لـ 1).",
        hint: "فوق 0.80 معناه إن التفاصيل والشكل العام محفوظين بدقة عالية جداً.",
      },
    },
    tip_de: {
      en: {
        title: "CIEDE2000 Color Error (ΔE2000)",
        badge: "Lower is better ↓",
        good: true,
        body: "Perceptual color distance in CIE Lab space modeled after human color vision. Measures true color accuracy free from RGB bias.",
        hint: "Under 10 indicates faithful colors; classical CLAHE/MSRCR often exceed 22–31.",
      },
      ar: {
        title: "فرق اللون البصري (ΔE2000)",
        badge: "أقل = أحسن ↓",
        good: true,
        body: "بيقيس فرق اللون الحقيقي بالطريقة اللي عين الإنسان بتشوف بيها (مساحة CIE Lab) — عشان نتأكد إن الألوان مقلبتش أخضر أو أزرق.",
        hint: "تحت 10 يعني ألوان أمينة جداً؛ الخوارزميات القديمة زي CLAHE بتعدّي 25–30.",
      },
    },
    tip_niqe: {
      en: {
        title: "NIQE (Natural Image Quality)",
        badge: "Lower is better ↓",
        good: true,
        body: "No-Reference quality evaluator used in CVPR 2026 Table 2. Compares local image statistics against pristine natural photographs — works on ANY upload!",
        hint: "Lower NIQE means cleaner, more photorealistic texture with fewer artifacts.",
      },
      ar: {
        title: "مقياس طبيعية الصورة (NIQE)",
        badge: "أقل = أحسن ↓",
        good: true,
        body: "مقياس علمي معتمد في جدول 2 من ورقة CVPR 2026 بيقيّم جودة وطبيعية الصورة من غير ما يحتاج صورة مرجعية — شغّال على أي صورة ترفعها!",
        hint: "كل ما الرقم يقل يبقى الملمس طبيعي والنويز والتشوهات أقل.",
      },
    },
    tip_clipped: {
      en: {
        title: "Clipped Highlights",
        badge: "Closer to 0% ↓",
        good: true,
        body: "Percentage of pixels pushed to pure white (255), where bright detail is permanently lost.",
        hint: "0.00% means lamps, skies, and bright surfaces kept all their texture.",
      },
      ar: {
        title: "المناطق المحروقة (Clipped Highlights)",
        badge: "أقرب لـ 0% ↓",
        good: true,
        body: "نسبة البكسلات اللي اتفتّحت زيادة عن اللزوم وبقت أبيض صافي وفقدت تفاصيلها.",
        hint: "لما تكون 0.00% معناه إن اللمبات والسما والأماكن الفاتحة حافظت على كل تفاصيلها.",
      },
    },
    tip_illum_stack: {
      en: {
        title: "Illumination Prior Stack (K_L = 4)",
        badge: "Zero Params",
        body: "Instead of forcing a tiny network to guess brightness from raw RGB, Multinex feeds 4 complementary physical luminance formulas right at the input.",
        hint: "Ablation on Tesla T4 proved multi-priors add +0.55 to +0.60 dB over single-prior.",
      },
      ar: {
        title: "خرائط الإضاءة التحليلية (K_L = 4)",
        badge: "بدون بارامترات",
        body: "بدل ما الشبكة الصغيرة تتعب وتخمّن الإضاءة من RGB خام، البحث بيحسب 4 معادلات إضاءة فيزيائية مختلفة ويدخلهم جاهزين للشبكة.",
        hint: "تجربة Tesla T4 أثبتت إن تعدد الخرائط بيزوّد الدقة +0.55 لـ +0.60 dB عن خريطة واحدة.",
      },
    },
    tip_chroma_stack: {
      en: {
        title: "Chrominance Prior Stack (K_C = 5)",
        badge: "Color Fidelity",
        body: "Extracts illumination-invariant color cues (r, g chromaticity, BT.601 Cb/Cr, and HSV saturation) so brightening shadows never shifts hues.",
        hint: "Notice how objects keep clear color separation even in near-pitch-black areas.",
      },
      ar: {
        title: "خرائط الألوان التحليلية (K_C = 5)",
        badge: "ثبات الألوان",
        body: "بتفصل اللون الحقيقي للأجسام عن شدة الإضاءة (باستخدام Cb, Cr و r, g و S) عشان لما ننوّر الضلمة الألوان تفضل حقيقية وما تبهتش.",
        hint: "بص في خرائط r و g هتلاقي الألوان واضحة حتى جوه الأماكن اللي كانت سودة تماماً!",
      },
    },
    tip_retinex_fusion: {
      en: {
        title: "Attention & Retinex Residual (Î = I + Ĉ ⊙ L̂)",
        badge: "Enhancement > Reconstruction",
        body: "Rather than redrawing the whole image from scratch, Multinex predicts only the multiplicative light/color correction Δ and adds it directly to your input.",
        hint: "That's why even 696 parameters (Multinex-Nano) preserve crisp original textures!",
      },
      ar: {
        title: "الـ Attention ودمج Retinex Residual",
        badge: "تحسين مش إعادة رسم",
        body: "بدل ما الموديل يعيد رسم الصورة من الصفر ويبوظ التفاصيل، بيتوقع بس التعديل المطلوب (Δ = Ĉ ⊙ L̂) ويجمعه على صورتك الأصلية مباشرة.",
        hint: "ده السر إن حتى نسخة Nano بـ 696 باراميتر بس بتحافظ على حدة التفاصيل الأصلية!",
      },
    },
  };

  const INFO_SVG = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="9.5"/><path d="M12 16v-4.5"/><circle cx="12" cy="8" r="0.6" fill="currentColor"/></svg>`;

  const SAMPLE_I18N = {
    lolv1_1: { en: ["LOL-v1 #1", "Real Indoor Bookshelf"], ar: ["LOL-v1 #1", "مكتبة منزلية حقيقية"] },
    lolv1_22: { en: ["LOL-v1 #2", "Real Living Room"], ar: ["LOL-v1 #2", "غرفة معيشة مظلمة"] },
    lolv1_111: { en: ["LOL-v1 #3", "Real Arcade / Hallway"], ar: ["LOL-v1 #3", "ممر وإضاءة مختلطة"] },
    lolv1_748: { en: ["LOL-v1 #4", "Real Stadium / Exterior"], ar: ["LOL-v1 #4", "مشهد خارجي ليلي"] },
  };

  function renderSampleStrip() {
    el.sampleStrip.innerHTML = "";
    state.samples.forEach((sample, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      const isAct = state.activeSampleId ? state.activeSampleId === sample.id : idx === 0 && !state.uploadedFile;
      btn.className = `sample-card${isAct ? " is-active" : ""}`;
      const loc = SAMPLE_I18N[sample.id]?.[state.lang];
      const name = loc ? loc[0] : sample.title.split("·")[0].trim();
      const sub = loc ? loc[1] : sample.title.split("·")[1]?.trim() || "";
      btn.innerHTML = `
        <img class="sample-thumb" src="/api/samples/${sample.id}/input" alt="${name}" />
        <span class="sample-meta">
          <span class="sample-name">${name}</span>
          <span class="sample-sub">${sub}</span>
        </span>
      `;
      btn.addEventListener("click", () => {
        state.uploadedFile = null;
        state.activeSampleId = sample.id;
        document.querySelectorAll(".sample-card").forEach((c) => c.classList.remove("is-active"));
        btn.classList.add("is-active");
        runEnhancement({ includeBaselines: state.activeTab === "baselines" });
      });
      el.sampleStrip.appendChild(btn);
    });
  }

  /* -------------------- Bilingual Localization (EN + Egyptian Arabic RTL) -------------------- */
  function applyLanguage(lang) {
    state.lang = lang === "ar" ? "ar" : "en";
    localStorage.setItem("multinex_lang", state.lang);
    document.documentElement.lang = state.lang === "ar" ? "ar" : "en";
    document.documentElement.dir = state.lang === "ar" ? "rtl" : "ltr";

    el.langToggle.textContent = t("langBtn");

    document.querySelectorAll("[data-i18n]").forEach((node) => {
      const key = node.getAttribute("data-i18n");
      if (!key) return;
      const val = t(key);
      if (val.includes("<")) {
        node.innerHTML = val;
      } else {
        node.textContent = val;
      }
    });

    if (state.lastResponse) {
      el.paramBadge.textContent = `${state.lastResponse.model.params_count.toLocaleString()} ${t("params_suffix")}`;
      const hasRef = Boolean(state.lastResponse.has_reference && state.lastResponse.metrics.psnr !== null);
      el.refTag.textContent = hasRef ? t("ref_full") : t("ref_none");
      renderTrace(state.lastResponse.trace);
      if (state.lastResponse.baselines) renderBaselines(state.lastResponse);
    }
    if (state.benchmarksData) {
      renderBenchmarks(state.benchmarksData);
    }

    if (state.samples.length > 0) {
      renderSampleStrip();
    }

    // Recompute Apple Segmented Control pill accurately after layout direction change
    requestAnimationFrame(positionSegmentedThumb);
  }

  /* -------------------- Segmented Control Indicator (LTR + RTL Pixel-Exact) -------------------- */
  function positionSegmentedThumb() {
    const activeBtn = el.segmentedBtns.find((b) => b.dataset.tab === state.activeTab);
    if (!activeBtn || !el.segmented) return;
    const segRect = el.segmented.getBoundingClientRect();
    const btnRect = activeBtn.getBoundingClientRect();
    const x = btnRect.left - segRect.left - 3;
    el.segmentedThumb.style.left = "3px";
    el.segmentedThumb.style.right = "auto";
    el.segmentedThumb.style.width = `${btnRect.width}px`;
    el.segmentedThumb.style.transform = `translateX(${x}px)`;
  }

  function switchTab(tab) {
    state.activeTab = tab;
    el.segmentedBtns.forEach((btn) => {
      const isAct = btn.dataset.tab === tab;
      btn.classList.toggle("is-active", isAct);
      btn.setAttribute("aria-selected", String(isAct));
    });
    Object.entries(el.views).forEach(([key, node]) => {
      node.hidden = key !== tab;
      node.classList.toggle("is-active", key === tab);
    });
    positionSegmentedThumb();

    if (tab === "benchmarks" && !state.benchmarksData) {
      loadBenchmarks();
    }
    if (tab === "baselines" && state.lastResponse && !state.lastResponse.baselines) {
      runEnhancement({ includeBaselines: true });
    }
  }

  /* -------------------- Appearance (Light / Darkroom) -------------------- */
  function setTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    const isDark = theme === "dark";
    el.themeIconSun.hidden = isDark;
    el.themeIconMoon.hidden = !isDark;
    if (state.lastResponse) {
      drawHistogram(state.lastResponse.input_histogram, state.lastResponse.output_histogram);
    }
  }

  /* -------------------- 60 FPS Client-Side Retinex Blending -------------------- */
  function loadImageObj(src) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = reject;
      img.src = src;
    });
  }

  async function cacheBlendBuffers(inputSrc, enhancedSrc) {
    const [inImg, enhImg] = await Promise.all([loadImageObj(inputSrc), loadImageObj(enhancedSrc)]);
    const w = enhImg.naturalWidth;
    const h = enhImg.naturalHeight;
    state.imgW = w;
    state.imgH = h;

    el.canvasEnhanced.width = w;
    el.canvasEnhanced.height = h;

    const tmp = document.createElement("canvas");
    tmp.width = w;
    tmp.height = h;
    const tctx = tmp.getContext("2d", { willReadFrequently: true });

    tctx.drawImage(inImg, 0, 0, w, h);
    state.inPixels = new Uint8ClampedArray(tctx.getImageData(0, 0, w, h).data);

    tctx.clearRect(0, 0, w, h);
    tctx.drawImage(enhImg, 0, 0, w, h);
    state.enhPixels = new Uint8ClampedArray(tctx.getImageData(0, 0, w, h).data);

    renderBlendedCanvas(state.strength);
  }

  function renderBlendedCanvas(alpha) {
    if (!state.inPixels || !state.enhPixels) return;
    const ctx = el.canvasEnhanced.getContext("2d");
    const outImg = ctx.createImageData(state.imgW, state.imgH);
    const out = outImg.data;
    const srcA = state.inPixels;
    const srcB = state.enhPixels;
    const len = out.length;

    if (Math.abs(alpha - 1.0) < 1e-4) {
      out.set(srcB);
    } else {
      for (let i = 0; i < len; i += 4) {
        out[i] = srcA[i] + alpha * (srcB[i] - srcA[i]);
        out[i + 1] = srcA[i + 1] + alpha * (srcB[i + 1] - srcA[i + 1]);
        out[i + 2] = srcA[i + 2] + alpha * (srcB[i + 2] - srcA[i + 2]);
        out[i + 3] = 255;
      }
    }
    ctx.putImageData(outImg, 0, 0);
  }

  /* -------------------- Clip-Path Split Comparison & Zoom -------------------- */
  function applySplit(pct) {
    const clamped = Math.max(0, Math.min(100, pct));
    state.splitPct = clamped;
    const rightInset = state.isPeeking ? 0 : 100 - clamped;
    el.imgInput.style.clipPath = `inset(0 ${rightInset}% 0 0)`;
    el.compareDivider.style.left = `${clamped}%`;
    el.compareDivider.style.opacity = state.isPeeking ? "0" : "1";
  }

  function applyZoom(zoom) {
    state.zoom = zoom;
    el.stageZoomLayer.style.transform = `scale(${zoom})`;
    el.zoomBtns.forEach((b) => b.classList.toggle("is-active", parseFloat(b.dataset.zoom) === zoom));
  }

  function initCompareSlider() {
    let dragging = false;

    const updateFromClientX = (clientX) => {
      const rect = el.compareStage.getBoundingClientRect();
      const pct = ((clientX - rect.left) / Math.max(rect.width, 1)) * 100;
      applySplit(pct);
    };

    el.compareStage.addEventListener("pointerdown", (e) => {
      if (dragging) return;
      dragging = true;
      el.compareStage.classList.add("is-dragging");
      el.compareStage.setPointerCapture(e.pointerId);
      updateFromClientX(e.clientX);
    });

    el.compareStage.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      updateFromClientX(e.clientX);
    });

    const stopDrag = (e) => {
      if (!dragging) return;
      dragging = false;
      el.compareStage.classList.remove("is-dragging");
      try {
        el.compareStage.releasePointerCapture(e.pointerId);
      } catch (_) {}
    };

    el.compareStage.addEventListener("pointerup", stopDrag);
    el.compareStage.addEventListener("pointercancel", stopDrag);

    el.compareStage.addEventListener("keydown", (e) => {
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        applySplit(state.splitPct - 3);
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        applySplit(state.splitPct + 3);
      }
    });

    const startPeek = () => {
      state.isPeeking = true;
      applySplit(state.splitPct);
    };
    const endPeek = () => {
      if (!state.isPeeking) return;
      state.isPeeking = false;
      applySplit(state.splitPct);
    };

    el.peekBtn.addEventListener("pointerdown", startPeek);
    window.addEventListener("pointerup", endPeek);
    window.addEventListener("keydown", (e) => {
      if (
        e.code === "Space" &&
        document.activeElement.tagName !== "INPUT" &&
        document.activeElement.tagName !== "SELECT"
      ) {
        e.preventDefault();
        startPeek();
      }
    });
    window.addEventListener("keyup", (e) => {
      if (e.code === "Space") endPeek();
    });
  }

  /* -------------------- Drag & Drop Upload -------------------- */
  function initDropZone() {
    let dragCounter = 0;

    el.dropZone.addEventListener("dragenter", (e) => {
      e.preventDefault();
      dragCounter++;
      el.dropVeil.hidden = false;
    });
    el.dropZone.addEventListener("dragover", (e) => {
      e.preventDefault();
    });
    el.dropZone.addEventListener("dragleave", () => {
      dragCounter = Math.max(0, dragCounter - 1);
      if (dragCounter === 0) el.dropVeil.hidden = true;
    });
    el.dropZone.addEventListener("drop", (e) => {
      e.preventDefault();
      dragCounter = 0;
      el.dropVeil.hidden = true;
      const file = e.dataTransfer?.files?.[0];
      if (file && file.type.startsWith("image/")) {
        handleUploadedFile(file);
      }
    });

    el.fileInput.addEventListener("change", (e) => {
      const file = e.target.files?.[0];
      if (file) handleUploadedFile(file);
    });
  }

  function handleUploadedFile(file) {
    state.uploadedFile = file;
    state.activeSampleId = null;
    document.querySelectorAll(".sample-card").forEach((c) => c.classList.remove("is-active"));
    runEnhancement({ includeBaselines: state.activeTab === "baselines" });
  }

  /* -------------------- Apple Photos-Style Canvas Histogram -------------------- */
  function drawHistogram(inHist, outHist) {
    const canvas = el.histogramCanvas;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    const isDark = document.documentElement.getAttribute("data-theme") === "dark";

    ctx.strokeStyle = isDark ? "rgba(255,255,255,0.06)" : "rgba(0,0,0,0.06)";
    ctx.lineWidth = 1;
    for (let i = 1; i < 4; i++) {
      const x = Math.round((w * i) / 4) + 0.5;
      ctx.beginPath();
      ctx.moveTo(x, 6);
      ctx.lineTo(x, h - 6);
      ctx.stroke();
    }

    const drawCurve = (vals, fill, stroke, lineWidth = 1.4) => {
      if (!vals || !vals.length) return;
      const n = vals.length;
      ctx.beginPath();
      ctx.moveTo(0, h);
      for (let i = 0; i < n; i++) {
        const x = (i / (n - 1)) * w;
        const y = h - vals[i] * (h - 14) - 4;
        ctx.lineTo(x, y);
      }
      ctx.lineTo(w, h);
      ctx.closePath();
      if (fill) {
        ctx.fillStyle = fill;
        ctx.fill();
      }
      if (stroke) {
        ctx.strokeStyle = stroke;
        ctx.lineWidth = lineWidth;
        ctx.stroke();
      }
    };

    drawCurve(
      inHist?.luma,
      isDark ? "rgba(160,160,170,0.18)" : "rgba(110,110,115,0.18)",
      isDark ? "rgba(160,160,170,0.45)" : "rgba(110,110,115,0.45)",
      1.2
    );
    drawCurve(outHist?.r, "rgba(255, 59, 48, 0.16)", "rgba(255, 59, 48, 0.72)", 1.3);
    drawCurve(outHist?.g, "rgba(52, 199, 89, 0.16)", "rgba(52, 199, 89, 0.72)", 1.3);
    drawCurve(outHist?.b, "rgba(0, 122, 255, 0.18)", "rgba(0, 122, 255, 0.80)", 1.3);
    drawCurve(
      outHist?.luma,
      null,
      isDark ? "rgba(245,245,247,0.9)" : "rgba(29,29,31,0.85)",
      1.6
    );
  }

  /* -------------------- Core API Enhancement Call -------------------- */
  let activeRequestId = 0;

  function setButtonLoading(btn, isLoading, loadingText, idleText) {
    if (!btn) return;
    btn.disabled = isLoading;
    if (isLoading) {
      btn.innerHTML = `<span class="btn-spinner" aria-hidden="true"></span><span>${loadingText}</span>`;
    } else {
      btn.textContent = idleText;
    }
  }

  function renderBaselineSkeletons(count = 6) {
    el.baselinesGrid.innerHTML = Array.from({ length: count })
      .map(
        () => `
        <div class="skeleton-card" aria-hidden="true">
          <div class="skeleton-media"></div>
          <div class="skeleton-body">
            <div class="skeleton-line med"></div>
            <div class="skeleton-line short"></div>
          </div>
        </div>
      `
      )
      .join("");
  }

  async function runEnhancement({ includeBaselines = false } = {}) {
    if (!state.uploadedFile && !state.activeSampleId) return;

    const reqId = ++activeRequestId;
    el.loadingVeil.hidden = false;
    el.statusDot.classList.add("is-busy");
    el.topProgress.classList.add("is-active");
    el.canvasMeta.textContent = state.selfEnsemble ? t("status_tta") : t("status_enhancing");

    if (includeBaselines) {
      setButtonLoading(el.runBaselinesBtn, true, t("btn_comparing"), t("btn_run_baselines"));
      if (!el.baselinesGrid.children.length) {
        renderBaselineSkeletons(6);
      } else {
        el.baselinesGrid.classList.add("is-loading");
      }
    }

    const fd = new FormData();
    if (state.uploadedFile) {
      fd.append("file", state.uploadedFile);
    } else {
      fd.append("sample_id", state.activeSampleId);
    }
    fd.append("model", state.selectedModel);
    fd.append("backend", state.selectedBackend);
    fd.append("strength", "1.0");
    fd.append("self_ensemble", String(state.selfEnsemble));
    fd.append("include_trace", String(state.selectedBackend === "pytorch" && !state.selfEnsemble));
    fd.append("include_baselines", String(includeBaselines));

    try {
      const resp = await fetch("/api/enhance", { method: "POST", body: fd });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({ detail: resp.statusText }));
        throw new Error(err.detail || "Enhancement failed");
      }
      const data = await resp.json();
      if (reqId !== activeRequestId) return;

      state.lastResponse = data;
      await renderEnhancementResult(data);
    } catch (err) {
      el.canvasMeta.textContent = `Error: ${err.message}`;
    } finally {
      if (reqId === activeRequestId) {
        el.loadingVeil.hidden = true;
        el.statusDot.classList.remove("is-busy");
        el.topProgress.classList.remove("is-active");
        el.baselinesGrid.classList.remove("is-loading");
        if (includeBaselines) {
          setButtonLoading(el.runBaselinesBtn, false, t("btn_comparing"), t("btn_run_baselines"));
        }
      }
    }
  }

  async function renderEnhancementResult(data) {
    el.imgInput.src = data.input_image;
    await cacheBlendBuffers(data.input_image, data.enhanced_image);

    el.enhancedLabel.textContent = data.model.display_name.split("·")[0].trim();
    el.downloadBtn.disabled = false;

    const ttaLabel = data.model.self_ensemble ? " · 8×TTA" : "";
    el.canvasMeta.textContent = `${data.model.display_name}${ttaLabel} · ${data.model.latency_ms.toFixed(1)} ms`;
    el.paramBadge.textContent = `${data.model.params_count.toLocaleString()} ${t("params_suffix")}`;
    el.metricLatency.textContent = `${data.model.latency_ms.toFixed(1)} ms`;
    el.metricResolution.textContent = `${data.resolution.width}×${data.resolution.height}`;
    el.metricMode.textContent = `${data.model.backend.toUpperCase()}${ttaLabel}${data.model.tiled ? " · Tiled" : ""}`;

    const m = data.metrics;
    el.mGain.textContent = `${m.luminance_gain.toFixed(2)}×`;
    el.mEntropy.textContent = m.entropy.toFixed(3);
    el.mLoe.textContent = m.loe.toFixed(1);
    el.mColor.textContent = m.colorfulness.toFixed(1);
    el.mNiqe.textContent = m.niqe != null ? m.niqe.toFixed(2) : "—";
    el.mClipped.textContent = `${(m.clipped_ratio * 100).toFixed(2)}%`;

    const hasRef = Boolean(data.has_reference && m.psnr !== null);
    el.refTag.textContent = hasRef ? t("ref_full") : t("ref_none");
    el.tilePsnr.hidden = !hasRef;
    el.tileSsim.hidden = !hasRef;
    el.tileDe.hidden = !hasRef;
    if (hasRef) {
      el.mPsnr.textContent = `${m.psnr.toFixed(2)} dB`;
      el.mSsim.textContent = m.ssim.toFixed(4);
      el.mDe.textContent = m.delta_e2000.toFixed(2);
    }

    drawHistogram(data.input_histogram, data.output_histogram);
    renderTrace(data.trace);
    if (data.baselines) {
      renderBaselines(data);
    }
  }

  /* -------------------- Priors & Retinex Trace Renderer -------------------- */
  function createMapCard(src, title, eq) {
    const card = document.createElement("div");
    card.className = "map-card";
    card.innerHTML = `
      <img src="${src}" alt="${title}" loading="lazy" />
      <div class="map-caption">
        <span class="map-name">${title}</span>
        <span class="map-eq" dir="ltr">${eq}</span>
      </div>
    `;
    return card;
  }

  function renderTrace(trace) {
    if (!trace) {
      el.traceNotice.hidden = false;
      el.traceContent.hidden = true;
      return;
    }
    el.traceNotice.hidden = true;
    el.traceContent.hidden = false;

    const isAr = state.lang === "ar";
    el.illumPriorsGrid.innerHTML = "";
    Object.entries(trace.illum_priors).forEach(([k, src]) => {
      const info = PRIOR_EQUATIONS[k] || { en: k, ar: k, eq: "analytic prior" };
      el.illumPriorsGrid.appendChild(createMapCard(src, isAr ? info.ar : info.en, info.eq));
    });

    el.chromaPriorsGrid.innerHTML = "";
    Object.entries(trace.chroma_priors).forEach(([k, src]) => {
      const info = PRIOR_EQUATIONS[k] || { en: k, ar: k, eq: "color prior" };
      el.chromaPriorsGrid.appendChild(createMapCard(src, isAr ? info.ar : info.en, info.eq));
    });

    el.retinexGrid.innerHTML = "";
    if (trace.illum_attention) {
      el.retinexGrid.appendChild(
        createMapCard(
          trace.illum_attention,
          isAr ? "قناع انتباه الإضاءة" : "Illum Attention Mask",
          "σ(Proj(DW7×7(L_stack)))"
        )
      );
    }
    if (trace.chroma_attention) {
      el.retinexGrid.appendChild(
        createMapCard(
          trace.chroma_attention,
          isAr ? "قناع انتباه الألوان" : "Chroma Attention Mask",
          "σ(Proj(DW7×7(C_stack)))"
        )
      );
    }
    el.retinexGrid.appendChild(
      createMapCard(
        trace.luma_hat,
        isAr ? "توقع الإضاءة L̂" : "Predicted Luma L̂",
        "Head_luma(f_L) ∈ R^(1×H×W)"
      )
    );
    el.retinexGrid.appendChild(
      createMapCard(
        trace.chroma_hat,
        isAr ? "توقع الألوان Ĉ" : "Predicted Chroma Ĉ",
        "Head_chroma(f_C) ∈ R^(3×H×W)"
      )
    );
    el.retinexGrid.appendChild(
      createMapCard(
        trace.retinex_delta,
        isAr ? "فرق Retinex المضاف Δ" : "Retinex Residual Δ",
        "Δ = Ĉ ⊙ L̂  →  Î = I + Δ"
      )
    );
  }

  /* -------------------- Baselines Live Grid -------------------- */
  function renderBaselines(data) {
    el.baselinesGrid.innerHTML = "";

    const items = [
      {
        title: `${data.model.display_name} (CVPR 2026)`,
        image: data.enhanced_image,
        latency_ms: data.model.latency_ms,
        metrics: data.metrics,
        featured: true,
      },
      ...Object.entries(data.baselines).map(([name, info]) => ({
        title:
          {
            clahe: "CLAHE (CIE LAB)",
            msrcr: "MSRCR (Multi-Scale Retinex)",
            lime: "LIME (Guided Illumination)",
            gamma: "Adaptive Gamma",
          }[name] || name.toUpperCase(),
        image: info.image,
        latency_ms: info.latency_ms,
        metrics: info.metrics,
        featured: false,
      })),
    ];

    if (data.reference_image) {
      items.push({
        title: state.lang === "ar" ? "الصورة المرجعية الأصلية (Ground Truth)" : "Ground Truth Reference",
        image: data.reference_image,
        latency_ms: 0,
        metrics: null,
        featured: false,
      });
    }

    items.forEach((item) => {
      const card = document.createElement("div");
      card.className = `baseline-card${item.featured ? " is-featured" : ""}`;
      const m = item.metrics;
      const statsHtml = m
        ? `
          <div class="baseline-stats">
            <div><span>${m.psnr != null ? "PSNR" : t("m_gain")}</span><strong>${m.psnr != null ? `${m.psnr.toFixed(2)} dB` : `${m.luminance_gain.toFixed(2)}×`}</strong></div>
            <div><span>${m.ssim != null ? "SSIM" : "NIQE"}</span><strong>${m.ssim != null ? m.ssim.toFixed(4) : (m.niqe != null ? m.niqe.toFixed(2) : "—")}</strong></div>
            <div><span>${t("cell_latency")}</span><strong>${item.latency_ms.toFixed(1)} ms</strong></div>
          </div>`
        : `<div class="baseline-stats"><div><span>Target</span><strong>${t("ref_scene")}</strong></div></div>`;

      card.innerHTML = `
        <img src="${item.image}" alt="${item.title}" />
        <div class="baseline-body">
          <div class="baseline-top">
            <span class="baseline-title">${item.title}</span>
            ${item.featured ? `<span class="mono-pill">${t("paper_method")}</span>` : ""}
          </div>
          ${statsHtml}
        </div>
      `;
      el.baselinesGrid.appendChild(card);
    });
  }

  /* -------------------- Benchmarks View -------------------- */
  function renderBenchmarks(data) {
    if (data.dataset && el.benchDatasetTag) {
      el.benchDatasetTag.textContent = data.dataset;
    }

    el.compBenchTableBody.innerHTML = data.comparative_benchmark
      .map((row) => {
        const isPaper = row.method.toLowerCase().includes("multinex");
        return `
          <tr class="${isPaper ? "is-highlight" : ""}">
            <td>${row.method}</td>
            <td class="num">${row.params ? row.params.toLocaleString() : "0"}</td>
            <td class="num">${row.psnr.toFixed(2)} dB</td>
            <td class="num">${row.ssim.toFixed(4)}</td>
            <td class="num">${row.niqe != null ? row.niqe.toFixed(2) : "—"}</td>
            <td class="num">${row.delta_e2000.toFixed(2)}</td>
            <td class="num">${row.entropy.toFixed(3)}</td>
            <td class="num">${row.loe.toFixed(1)}</td>
            <td class="num">${row.latency_ms.toFixed(1)} ms</td>
          </tr>
        `;
      })
      .join("");

    el.onnxCards.innerHTML = data.onnx_runtime_benchmark
      .map(
        (row) => `
        <div class="onnx-card">
          <div class="onnx-title">
            <span>${row.model_name}</span>
            <span class="mono-pill">${row.speedup.toFixed(2)}× ${t("speedup_suffix")}</span>
          </div>
          <div class="onnx-row">
            <div>PyTorch CPU<strong>${row.pytorch_ms.toFixed(1)} ms</strong></div>
            <div>ONNX CPU<strong>${row.onnx_ms.toFixed(1)} ms</strong></div>
            <div>Max Parity Δ<strong>${row.max_abs_diff.toExponential(1)}</strong></div>
            <div>ONNX Size<strong>${row.onnx_size_kb.toFixed(1)} KB</strong></div>
          </div>
        </div>
      `
      )
      .join("");

    el.ablationTableBody.innerHTML = data.architecture_ablation
      .map(
        (row) => `
        <tr>
          <td>${row.config}</td>
          <td class="num">${row.illum_priors} / ${row.chroma_priors}</td>
          <td class="num">${row.params.toLocaleString()}</td>
          <td class="num">${row.latency_256_ms.toFixed(1)} ms</td>
        </tr>
      `
      )
      .join("");

    if (data.colab_gpu && el.colabGpuPanel) {
      el.colabGpuPanel.hidden = false;
      el.colabTable1Body.innerHTML = data.colab_gpu.table1_gpu_eval15
        .map(
          (r) => `
          <tr class="${r.model.includes("8x TTA") ? "is-highlight" : ""}">
            <td>${r.model}</td>
            <td class="num">${r.psnr.toFixed(2)} dB</td>
            <td class="num">${r.ssim.toFixed(4)}</td>
            <td class="num">${r.delta_e2000.toFixed(2)}</td>
            <td class="num">${r.gpu_ms.toFixed(2)} ms</td>
          </tr>
        `
        )
        .join("");

      el.colabAblationBody.innerHTML = data.colab_gpu.gpu_trained_ablation
        .map(
          (r) => `
          <tr class="${r.config.includes("Full Multinex") ? "is-highlight" : ""}">
            <td>${r.config}</td>
            <td class="num">${r.epoch1_psnr.toFixed(2)} dB</td>
            <td class="num">${r.best_val_psnr.toFixed(2)} dB</td>
            <td class="num">${r.best_val_ssim.toFixed(4)}</td>
          </tr>
        `
        )
        .join("");
    }
  }

  async function loadBenchmarks() {
    try {
      const resp = await fetch("/api/benchmarks");
      const data = await resp.json();
      if (!data.available) return;
      state.benchmarksData = data;
      renderBenchmarks(data);
    } catch (_) {}
  }

  /* -------------------- Initialization -------------------- */
  async function bootstrap() {
    initCompareSlider();
    initDropZone();
    initSmartPopovers();

    el.segmentedBtns.forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });
    window.addEventListener("resize", positionSegmentedThumb);

    el.langToggle.addEventListener("click", () => {
      applyLanguage(state.lang === "en" ? "ar" : "en");
    });

    el.themeToggle.addEventListener("click", () => {
      const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
      setTheme(next);
    });

    el.zoomBtns.forEach((btn) => {
      btn.addEventListener("click", () => applyZoom(parseFloat(btn.dataset.zoom)));
    });

    el.modelSelect.addEventListener("change", (e) => {
      state.selectedModel = e.target.value;
      runEnhancement({ includeBaselines: state.activeTab === "baselines" });
    });

    el.backendBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        state.selectedBackend = btn.dataset.backend;
        el.backendBtns.forEach((b) => b.classList.toggle("is-active", b === btn));
        runEnhancement({ includeBaselines: state.activeTab === "baselines" });
      });
    });

    // One-Click Switch to PyTorch & Inspect right from the Priors & Retinex tab!
    el.switchToPytorchBtn.addEventListener("click", async () => {
      setButtonLoading(el.switchToPytorchBtn, true, t("btn_switching"), t("btn_switch_pytorch"));
      state.selectedBackend = "pytorch";
      state.selfEnsemble = false;
      el.ttaToggle.checked = false;
      el.backendBtns.forEach((b) => b.classList.toggle("is-active", b.dataset.backend === "pytorch"));
      try {
        await runEnhancement({ includeBaselines: false });
      } finally {
        setButtonLoading(el.switchToPytorchBtn, false, t("btn_switching"), t("btn_switch_pytorch"));
      }
    });

    // Zero-latency 60 FPS client-side Retinex Strength slider
    let rafPending = false;
    el.strengthSlider.addEventListener("input", (e) => {
      state.strength = parseFloat(e.target.value);
      el.strengthValue.textContent = `${Math.round(state.strength * 100)}%`;
      if (!rafPending) {
        rafPending = true;
        requestAnimationFrame(() => {
          renderBlendedCanvas(state.strength);
          rafPending = false;
        });
      }
    });

    el.ttaToggle.addEventListener("change", (e) => {
      state.selfEnsemble = e.target.checked;
      runEnhancement({ includeBaselines: state.activeTab === "baselines" });
    });

    el.runBaselinesBtn.addEventListener("click", () => {
      runEnhancement({ includeBaselines: true });
    });

    el.downloadBtn.addEventListener("click", () => {
      if (!state.imgW) return;
      const a = document.createElement("a");
      a.href = el.canvasEnhanced.toDataURL("image/png");
      a.download = `multinex_${state.selectedModel}_${Math.round(state.strength * 100)}pct.png`;
      a.click();
    });

    const [healthResp, samplesResp] = await Promise.all([
      fetch("/api/health").then((r) => r.json()),
      fetch("/api/samples").then((r) => r.json()),
    ]);

    state.models = healthResp.models || [];
    el.modelSelect.innerHTML = state.models
      .map((m) => `<option value="${m.key}">${m.display_name} (${m.params})</option>`)
      .join("");
    el.modelSelect.value = state.selectedModel;

    state.samples = samplesResp.samples || [];
    if (state.samples.length > 0) {
      state.activeSampleId = state.samples[0].id;
    }

    applyLanguage(state.lang);
    applySplit(50);

    if (state.samples.length > 0) {
      await runEnhancement({ includeBaselines: false });
    }
  }

  document.addEventListener("DOMContentLoaded", bootstrap);
})();
