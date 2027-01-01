# Inventário de Skills Importadas — Projeto AlphaBuilder (Animação, 3D, Motion, Design & Humanizer)

Todas as skills abaixo foram importadas diretamente dos repositórios oficiais no GitHub para `.agents/skills/`, onde o Antigravity as descobre automaticamente no nível do workspace (conforme `agy-customizations`).

## Resumo por Categoria

| Categoria | Skill(s) Importada(s) | Repositório de Origem | Popularidade (GitHub) | Papel no Projeto / Apresentação |
| :--- | :--- | :--- | :---: | :--- |
| **Anti-AI-Slop & Direção de Arte** | `impeccable` (+ 10 playbooks: `craft`, `craft-floor`, `typeset`, `animate`, `colorize`, `layout`, `critique`, `bolder`, `polish`, `visualize`) | [`pbakaus/impeccable`](https://github.com/pbakaus/impeccable) | `135k ★` | Direção de arte rigorosa, auditoria anti-slop, escala tipográfica, contraste perceptual e revisão crítica de layout. |
| **Anti-AI-Slop & Identidade Visual** | `frontend-design` | [`anthropics/skills`](https://github.com/anthropics/skills) | `214k ★` | Elimina estéticas genéricas de IA (cream+terracotta padrão, cards SaaS repetitivos, eyebrows all-caps, palavras em itálico decorativo) e ancora a UI no domínio real do produto. |
| **Escrita Natural (Anti-Texto de IA)** | `humanizer` | [`blader/humanizer`](https://github.com/blader/humanizer) | `86,5k ★` | Remove padrões clássicos de texto gerado por IA (*not-X-but-Y*, excesso de travessões, frases de efeito artificiais, jargão inflado, tríades forçadas) preservando precisão técnica e voz humana. |
| **Coreografia & Engenharia de Motion** | `emil-design-eng`, `choreograph`, `animation-vocabulary`, `improve-animations`, `learn-taste`, `apple-design` | [`emilkowalski/skills`](https://github.com/emilkowalski/skills) | `69,9k ★` | Filosofia de motion de Emil Kowalski: casting de elementos (*Lead / Support / Decoration / Static*), sobreposição orgânica, curvas de desaceleração reais, interrupção limpa e *taste*. |
| **Animação Web Profissional (GSAP 3)** | `gsap-core`, `gsap-timeline`, `gsap-plugins`, `gsap-performance` | [`greensock/gsap-skills`](https://github.com/greensock/gsap-skills) | `20,9k ★` | Timelines sincronizadas, transições *Flip* / *clip-path* (portal radial), *stagger* não uniforme e performance de 60 fps. |
| **Storytelling Matemático (3Blue1Brown)** | `manim-composer`, `manimce-best-practices` | [`adithya-s-k/manim_skill`](https://github.com/adithya-s-k/manim_skill) | `1,5k ★` | Ritmo visual matemático estilo 3Blue1Brown: revelação progressiva, transformações geométricas contínuas e foco visual sem poluição. |
| **Renderização 3D WebGL / PBR (Three.js)** | `threejs-fundamentals`, `threejs-lighting`, `threejs-materials`, `threejs-loaders`, `threejs-animation`, `threejs-postprocessing`, `threejs-shaders` | [`CloudAI-X/threejs-skills`](https://github.com/CloudAI-X/threejs-skills) | `6,0k ★` | Iluminação HDRI (`RGBELoader` + `PMREMGenerator`), `ACESFilmicToneMapping`, sombras suaves, carregamento `GLTFLoader` PBR, shaders GLSL e pós-processamento. |
| **Modelagem 3D & Lookdev (Blender)** | `blender-hardsurface-modeling`, `blender-pbr-materials`, `blender-lighting-lookdev`, `blender-camera-framing`, `blender-export-pipelines` | [`EL4CTEO/blender-skills`](https://github.com/EL4CTEO/blender-skills) | `8,8k ★` | Modelagem hard-surface, materiais PBR, enquadramento de câmera e pipeline de exportação `.glb`/`.gltf` (compatível com o Blender 4.5 instalado localmente). |

## Complemento Avaliado (Opcional para Vídeos Programáticos)
- **`remotion-dev/skills`** (`10,7k ★`): excelente se decidirmos pré-renderizar algum clipe MP4 programático em React, mas não foi importada agora porque a apresentação principal será interativa em tempo real no navegador (Three.js + GSAP).
- **Plugin Blender no Antigravity Marketplace** (`antigravity-plugins-official/plugin/blender`): disponível no catálogo caso queira controlar o Blender 4.5 via MCP para renderizar ou editar cenas 3D diretamente.
