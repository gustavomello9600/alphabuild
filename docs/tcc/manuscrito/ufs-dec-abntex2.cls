%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% ufs-dec-abntex2.cls
%% Classe LaTeX baseada em abnTeX2 para Trabalhos de Conclusão de Curso (TCC)
%% Departamento de Engenharia Civil (DEC) / CCET / Universidade Federal de Sergipe
%%
%% Em conformidade com ABNT NBR 14724, NBR 6024, NBR 6027, NBR 6028, NBR 10520
%% e diretrizes editoriais do DEC/CCET/UFS.
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{ufs-dec-abntex2}[2026/12/26 v1.0 Modelo DEC/CCET/UFS baseado em abnTeX2]

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% OPÇÕES E CARREGAMENTO DA CLASSE BASE (abnTeX2)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% Garante suporte simultâneo a inglês (Abstract) e português do Brasil (padrão)
% sem conflito de opções quando abntex2 carregar babel internamente.
\PassOptionsToPackage{english,brazil}{babel}

\DeclareOption*{%
  \PassOptionsToClass{\CurrentOption}{abntex2}%
}

\ProcessOptions\relax

\LoadClass[
  sumario=tradicional,
  chapter=TITLE,
  12pt,
  openright,
  oneside,
  a4paper
]{abntex2}

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% PACOTES OBRIGATÓRIOS E TIPOGRAFIA (TIMES NEW ROMAN 12pt)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

\RequirePackage{cmap}                 % Mapeamento de caracteres UTF-8 no PDF
\RequirePackage[utf8]{inputenc}       % Codificação UTF-8
\RequirePackage[T1]{fontenc}          % Codificação de fontes T1

% Matemática antes de newtxmath para evitar conflitos de símbolos
\RequirePackage{amsmath}
\RequirePackage{mathtools}
\RequirePackage{amssymb}
\let\Bbbk\relax
\let\openbox\relax

% Fonte Times New Roman (texto e equações)
\RequirePackage{newtxtext}
\RequirePackage{newtxmath}

\RequirePackage{indentfirst}          % Recuo na primeira linha após títulos
\RequirePackage{etoolbox}             % Ganchos de ambiente (\AtBeginEnvironment)
\RequirePackage{microtype}            % Microtipografia e justificação refinada
\RequirePackage{xcolor}               % Controle de cores sóbrias
\RequirePackage{graphicx}             % Inclusão de figuras

% Tabelas e quadros
\RequirePackage{booktabs}
\RequirePackage{tabularx}
\RequirePackage{longtable}
\RequirePackage{multirow}
\RequirePackage{array}

% Unidades do Sistema Internacional (padrão brasileiro com vírgula decimal)
\RequirePackage{siunitx}
\sisetup{
  output-decimal-marker={,},
  group-separator={\,},
  group-minimum-digits=4,
  per-mode=symbol,
  mode=match,
  propagate-math-font=true,
  reset-math-version=false,
  reset-text-family=false,
  reset-text-series=false,
  reset-text-shape=false
}

% Diagramas vetoriais em TikZ
\RequirePackage{tikz}
\usetikzlibrary{
  arrows.meta,
  positioning,
  shapes.geometric,
  fit,
  backgrounds,
  calc
}

% Listagens de código e algoritmos
\RequirePackage{listings}
\RequirePackage[portuguese, ruled, linesnumbered]{algorithm2e}

% Caixas tipográficas (usado em pendenterevisao)
\RequirePackage{tcolorbox}
\tcbuselibrary{breakable, skins}

% Listas, colunas, subfiguras, páginas e links
\RequirePackage{enumitem}
\RequirePackage{multicol}
\RequirePackage{subcaption}
\RequirePackage{lastpage}
\RequirePackage{pdfpages}
\RequirePackage{url}
\RequirePackage{xurl}
\RequirePackage{breakurl}

% Citações ABNT autor-data
\RequirePackage[alf, abnt-emphasize=bf, abnt-etal-list=3]{abntex2cite}

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% MARGENS ABNT / DEC-UFS E ESPAÇAMENTO
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% Margens exatas ABNT / DEC-UFS: 3 cm superior e esquerda; 2 cm inferior e direita (A4)
\setlrmarginsandblock{3cm}{2cm}{*}
\setulmarginsandblock{3cm}{2cm}{*}
\checkandfixthelayout[fixed]

% Corpo do texto em espaçamento 1,5; parágrafo com recuo ABNT de 1,25 cm
\OnehalfSpacing
\setlength{\parindent}{1.25cm}
\setlength{\parskip}{0pt}

% Controle rigoroso de linhas órfãs e viúvas
\clubpenalty=10000
\widowpenalty=10000
\displaywidowpenalty=10000

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% LINKS E METADADOS DO PDF (SOBRIEDADE ACADÊMICA)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

\definecolor{decnavy}{RGB}{18,45,88}

\hypersetup{
  unicode=true,
  colorlinks=true,
  linkcolor=decnavy,
  citecolor=decnavy,
  filecolor=decnavy,
  urlcolor=decnavy,
  bookmarksdepth=4,
  breaklinks=true
}

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% COMANDOS DE METADADOS DO TCC (DEC/CCET/UFS)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

\providecommand{\imprimirsubtitulo}{}
\newcommand{\subtitulo}[1]{\renewcommand{\imprimirsubtitulo}{#1}}

\providecommand{\imprimircurso}{}
\newcommand{\curso}[1]{\renewcommand{\imprimircurso}{#1}}

\providecommand{\imprimirlinhadepesquisa}{}
\newcommand{\linhadepesquisa}[1]{\renewcommand{\imprimirlinhadepesquisa}{#1}}

\providecommand{\imprimirbancaexaminadora}{}
\newcommand{\bancaexaminadora}[1]{\renewcommand{\imprimirbancaexaminadora}{#1}}

\providecommand{\imprimirpalavraschavepdf}{}
\newcommand{\palavraschavepdf}[1]{\renewcommand{\imprimirpalavraschavepdf}{#1}}

% Valores institucionais padrão do DEC/CCET/UFS
\tipotrabalho{Trabalho de Conclusão de Curso}
\curso{Engenharia Civil}
\instituicao{%
  UNIVERSIDADE FEDERAL DE SERGIPE
  \par
  CENTRO DE CIÊNCIAS EXATAS E TECNOLOGIA
  \par
  DEPARTAMENTO DE ENGENHARIA CIVIL%
}
\preambulo{%
  Trabalho de Conclusão de Curso apresentado ao Departamento de Engenharia Civil
  da Universidade Federal de Sergipe (UFS) como requisito parcial para a obtenção
  do título de Bacharel em \imprimircurso.%
}
\local{São Cristóvão -- SE}
\data{\the\year}

\newcommand{\sehouversubtitulo}[1]{%
  \ifdefempty{\imprimirsubtitulo}{}{#1}%
}

\newcommand{\inserirInformacoesPDF}{%
  \ifdefempty{\imprimirsubtitulo}{%
    \hypersetup{%
      pdftitle={\imprimirtitulo},
      pdfauthor={\imprimirautor},
      pdfsubject={Trabalho de Conclusão de Curso em \imprimircurso\ -- DEC/CCET/UFS},
      pdfcreator={LaTeX com classe ufs-dec-abntex2 (abnTeX2)},
      pdfkeywords={\imprimirpalavraschavepdf}
    }%
  }{%
    \hypersetup{%
      pdftitle={\imprimirtitulo: \imprimirsubtitulo},
      pdfauthor={\imprimirautor},
      pdfsubject={Trabalho de Conclusão de Curso em \imprimircurso\ -- DEC/CCET/UFS},
      pdfcreator={LaTeX com classe ufs-dec-abntex2 (abnTeX2)},
      pdfkeywords={\imprimirpalavraschavepdf}
    }%
  }%
}

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% FORMATO DOS TÍTULOS (DIRETRIZES DEC-UFS + ABNT NBR 6024)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% 1ª ordem (Capítulo): 12pt, negrito, caixa alta, numerado à esquerda
% 2ª ordem (Seção):    12pt, negrito, minúsculas (inicial maiúscula), à esquerda, 6pt após
% 3ª ordem (Subseção): 12pt, negrito itálico, minúsculas, à esquerda
% 4ª ordem:            12pt, itálico, minúsculas, à esquerda
% 5ª ordem:            12pt, regular, minúsculas, à esquerda
\renewcommand{\ABNTEXchapterfont}{\rmfamily\bfseries}
\renewcommand{\ABNTEXchapterfontsize}{\normalsize}

\renewcommand{\ABNTEXsectionfont}{\rmfamily\bfseries}
\renewcommand{\ABNTEXsectionfontsize}{\normalsize}

\renewcommand{\ABNTEXsubsectionfont}{\rmfamily\bfseries\itshape}
\renewcommand{\ABNTEXsubsectionfontsize}{\normalsize}

\renewcommand{\ABNTEXsubsubsectionfont}{\rmfamily\itshape}
\renewcommand{\ABNTEXsubsubsectionfontsize}{\normalsize}

\renewcommand{\ABNTEXsubsubsubsectionfont}{\rmfamily\normalfont}
\renewcommand{\ABNTEXsubsubsubsectionfontsize}{\normalsize}

% Estilo de capítulo limpo (sem número gigante de 100pt)
\makechapterstyle{decufs}{%
  \renewcommand{\chapterheadstart}{}%
  \setlength{\beforechapskip}{0pt}%
  \setlength{\afterchapskip}{1.5\onelineskip}%
  \renewcommand{\chaptitlefont}{\ABNTEXchapterfont\ABNTEXchapterfontsize\color{black}}%
  \renewcommand{\chapnumfont}{\chaptitlefont}%
  \renewcommand{\parttitlefont}{\ABNTEXchapterfont\ABNTEXchapterfontsize\color{black}}%
  \renewcommand{\partnumfont}{\parttitlefont}%
  \renewcommand{\partnamefont}{\parttitlefont}%
  \setsecheadstyle{\ABNTEXsectionfont\ABNTEXsectionfontsize\raggedright}%
  \setsubsecheadstyle{\ABNTEXsubsectionfont\ABNTEXsubsectionfontsize\raggedright}%
  \setsubsubsecheadstyle{\ABNTEXsubsubsectionfont\ABNTEXsubsubsectionfontsize\raggedright}%
  \setsubsubsubsecheadstyle{\ABNTEXsubsubsubsectionfont\ABNTEXsubsubsubsectionfontsize\raggedright}%
  \setbeforesecskip{1.5\onelineskip}%
  \setaftersecskip{6pt}%
  \setbeforesubsecskip{1.2\onelineskip}%
  \setaftersubsecskip{6pt}%
  \setbeforesubsubsecskip{1.0\onelineskip}%
  \setaftersubsubsecskip{4pt}%
  \renewcommand{\chapternamenum}{}%
  \renewcommand{\printchaptername}{%
    \chaptitlefont%
    \ifthenelse{\boolean{abntex@apendiceousecao}}{\appendixname\space}{}%
  }%
  \renewcommand{\printchapternum}{%
    \tocprintchapter%
    \setboolean{abntex@innonumchapter}{false}%
    \chapnumfont%
    \thechapter%
    \ifthenelse{\boolean{abntex@apendiceousecao}}{%
      \tocinnonumchapter%
      \ABNTEXcaptiondelim%
    }{\hspace{0.6em}}%
  }%
  \renewcommand{\afterchapternum}{}%
  \renewcommand{\printchapternonum}{%
    \tocprintchapternonum%
    \setboolean{abntex@innonumchapter}{true}%
  }%
  \def\printchaptertitle##1{%
    \chaptitlefont%
    \ifthenelse{\boolean{abntex@innonumchapter}}{%
      \centering\ABNTEXchapterupperifneeded{##1}%
    }{%
      \ifthenelse{\boolean{abntex@apendiceousecao}}{%
        \centering\ABNTEXchapterupperifneeded{##1}%
      }{%
        \settowidth{\chapternamenumlength}{\printchaptername\printchapternum\afterchapternum}%
        \parbox[t]{\columnwidth-\chapternamenumlength}{\raggedright\ABNTEXchapterupperifneeded{##1}}%
      }%
    }%
  }%
}
\chapterstyle{decufs}

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% PAGINAÇÃO (CONTA A PARTIR DA FOLHA DE ROSTO; EXIBE A PARTIR DA INTRODUÇÃO)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

\makepagestyle{decufstextual}
\makeoddhead{decufstextual}{}{}{\ABNTEXfontereduzida\thepage}
\makeevenhead{decufstextual}{}{}{\ABNTEXfontereduzida\thepage}
\makeoddfoot{decufstextual}{}{}{}
\makeevenfoot{decufstextual}{}{}{}

\renewcommand{\textual}{%
  \pagestyle{decufstextual}%
  \aliaspagestyle{chapter}{decufstextual}%
  \aliaspagestyle{part}{decufstextual}%
  \nouppercaseheads%
  \bookmarksetup{startatroot}%
}

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% SUMÁRIO E REFERÊNCIAS (CONFORMIDADE TIPOGRÁFICA COM O TEXTO)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% Limita o Sumário até o nível de subseção (Capítulo, Seção e Subseção)
\settocdepth{subsection}

% Espaçamento vertical discreto entre capítulos no Sumário tradicional
\setlength{\cftbeforechapterskip}{0.6em}

% Títulos de capítulo em CAIXA ALTA no Sumário (mesma grafia do corpo)
\settocpreprocessor{chapter}{%
  \let\tempf@rtoc\f@rtoc%
  \def\f@rtoc{\texorpdfstring{\MakeTextUppercase{\tempf@rtoc}}{\tempf@rtoc}}%
}
\settocpreprocessor{part}{%
  \let\tempf@rtoc\f@rtoc%
  \def\f@rtoc{\texorpdfstring{\MakeTextUppercase{\tempf@rtoc}}{\tempf@rtoc}}%
}

% Fontes do Sumário espelhando a hierarquia tipográfica dos títulos
\renewcommand{\cftpartfont}{\rmfamily\bfseries}
\renewcommand{\cftchapterfont}{\rmfamily\bfseries}
\renewcommand{\cftchapterpagefont}{\rmfamily\bfseries}
\renewcommand{\cftsectionfont}{\rmfamily\bfseries}
\renewcommand{\cftsectionpagefont}{\rmfamily\bfseries}
\renewcommand{\cftsubsectionfont}{\rmfamily\bfseries\itshape}
\renewcommand{\cftsubsectionpagefont}{\rmfamily\bfseries\itshape}
\renewcommand{\cftsubsubsectionfont}{\rmfamily\itshape}
\renewcommand{\cftsubsubsectionpagefont}{\rmfamily\itshape}
\renewcommand{\cftparagraphfont}{\rmfamily\normalfont}
\renewcommand{\cftparagraphpagefont}{\rmfamily\normalfont}

% Separador com meia-risca nos apêndices e anexos também no Sumário
\cftinsertcode{A}{%
  \renewcommand*{\cftchapteraftersnum}{~\textendash~}%
  \setlength{\cftchapternumwidth}{2.2em}%
}
\AddToHook{env/apendicesenv/begin}{\cftinserthook{toc}{A}}
\AddToHook{env/anexosenv/begin}{\cftinserthook{toc}{A}}

% Referências: título centralizado em caixa alta, entrada no Sumário em caixa alta,
% corpo em espaço simples alinhado à esquerda (ABNT NBR 6023)
\renewcommand{\bibsection}{%
  \chapter*{\bibname}%
  \bibmark%
  \ifnobibintoc\else
    \phantomsection%
    \addcontentsline{toc}{chapter}{\texorpdfstring{\MakeTextUppercase{\bibname}}{\bibname}}%
  \fi
  \prebibhook%
}
\renewcommand{\prebibhook}{\SingleSpacing\raggedright}
\setlength{\bibitemsep}{10pt}

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% LEGENDAS, FONTES E AMBIENTES FLUTUANTES (QUADRO, CÓDIGO, ALGORITMO)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% Ambiente QUADRO (ABNT / memoir — definido ANTES do pacote float)
\newcommand{\quadroname}{Quadro}
\newcommand{\listofquadrosname}{Lista de quadros}

\newfloat[chapter]{quadro}{loq}{\quadroname}
\newlistof{listofquadros}{loq}{\listofquadrosname}
\newlistentry{quadro}{loq}{0}

\setfloatadjustment{quadro}{\centering}
\counterwithout{quadro}{chapter}
\renewcommand{\cftquadroname}{\quadroname\space}
\renewcommand*{\cftquadroaftersnum}{\hfill\textendash\hfill}
\setfloatlocations{quadro}{hbtp}

% Ambiente CÓDIGO (ABNT / memoir — definido ANTES do pacote float)
\newcommand{\codigoname}{Código}
\newcommand{\listofcodigosname}{Lista de códigos}

\newfloat[chapter]{codigo}{loc}{\codigoname}
\newlistof{listofcodigos}{loc}{\listofcodigosname}
\newlistentry{codigo}{loc}{0}

\setfloatadjustment{codigo}{\centering}
\counterwithout{codigo}{chapter}
\renewcommand{\cftcodigoname}{\codigoname\space}
\renewcommand*{\cftcodigoaftersnum}{\hfill\textendash\hfill}
\setfloatlocations{codigo}{hbtp}
\AtBeginEnvironment{codigo}{\SingleSpacing}

% Carrega o pacote float após definir os flutuantes nativos do memoir
\RequirePackage{float}

% Configuração unificada de \caption (ACIMA) e \legend / \fonte (ABAIXO)
\AtBeginDocument{%
  \DeclareCaptionLabelSeparator{abntdash}{~\textendash~}%
  \captionsetup{%
    format=hang,%
    labelseparator=abntdash,%
    font={footnotesize, stretch=1.0},%
    labelfont={footnotesize, bf},%
    position=top,%
    skip=6pt,%
    singlelinecheck=true%
  }%
  \captionsetup[sub]{%
    font={footnotesize, stretch=1.0},%
    labelfont={footnotesize, bf},%
    position=bottom,%
    skip=4pt%
  }%
}

\renewcommand{\legend}[1]{%
  \par\vspace{4pt}%
  {\linespread{1.0}\selectfont\ABNTEXfontereduzida\centering #1\par}%
}

\renewcommand{\fonte}[2][\fontename]{%
  \legend{#1: #2}%
}

% Configuração do pacote listings (monocromático elegante + suporte UTF-8 PT-BR)
\lstset{
  basicstyle=\ttfamily\footnotesize\linespread{1.0}\selectfont,
  numberstyle=\tiny\color{black!55},
  numbers=left,
  numbersep=8pt,
  backgroundcolor=\color{black!3},
  frame=single,
  rulecolor=\color{black!20},
  tabsize=2,
  breaklines=true,
  breakatwhitespace=true,
  commentstyle=\itshape\color{black!55},
  keywordstyle=\bfseries\color{decnavy},
  stringstyle=\color{black!75},
  showstringspaces=false,
  captionpos=t,
  inputencoding=utf8,
  extendedchars=true,
  literate=%
    {á}{{\'a}}1 {à}{{\`a}}1 {ã}{{\~a}}1 {â}{{\^a}}1
    {é}{{\'e}}1 {ê}{{\^e}}1 {í}{{\'i}}1
    {ó}{{\'o}}1 {ô}{{\^o}}1 {õ}{{\~o}}1
    {ú}{{\'u}}1 {ü}{{\"u}}1 {ç}{{\c{c}}}1
    {Á}{{\'A}}1 {À}{{\`A}}1 {Ã}{{\~A}}1 {Â}{{\^A}}1
    {É}{{\'E}}1 {Ê}{{\^E}}1 {Í}{{\'I}}1
    {Ó}{{\'O}}1 {Ô}{{\^O}}1 {Õ}{{\~O}}1
    {Ú}{{\'U}}1 {Ç}{{\c{C}}}1
}

% Ajuste visual discreto para algorithm2e em português
\SetAlgoCaptionSeparator{~\textendash~}
\SetAlCapFnt{\linespread{1.0}\selectfont\ABNTEXfontereduzida\bfseries}
\SetAlCapNameFnt{\linespread{1.0}\selectfont\ABNTEXfontereduzida}
\SetAlFnt{\linespread{1.0}\selectfont\small}
\renewcommand{\NlSty}[1]{\scriptsize\texttt{#1}}
\SetKwInOut{KwIn}{Entrada}
\SetKwInOut{KwOut}{Saída}
\SetKw{KwTo}{até}
\SetKw{Return}{retorna}
\SetKwIF{If}{ElseIf}{Else}{se}{então}{senão se}{senão}{fim}
\SetKwFor{While}{enquanto}{faça}{fim}
\SetKwFor{For}{para}{faça}{fim}
\SetKwFor{ForEach}{para cada}{faça}{fim}

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% AMBIENTE DE REVISÃO PÓS-TREINAMENTO (\begin{pendenterevisao})
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

\newtcolorbox{pendenterevisao}[1][Pendência pós-treinamento]{%
  enhanced,
  breakable,
  colback=black!3,
  colframe=black!15,
  borderline west={2pt}{0pt}{black!55},
  arc=1pt,
  boxrule=0.4pt,
  left=9pt,
  right=9pt,
  top=6pt,
  bottom=6pt,
  before skip=10pt,
  after skip=10pt,
  coltitle=black!80,
  colbacktitle=black!3,
  attach title to upper={:\quad},
  fonttitle=\rmfamily\bfseries\footnotesize,
  fontupper=\rmfamily\footnotesize\linespread{1.0}\selectfont,
  title={#1}
}

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% CAPA (PADRÃO DEC/CCET/UFS)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

\renewcommand{\imprimircapa}{%
  \begin{capa}%
    \begin{SingleSpacing}
      % Cabeçalho institucional com marcas oficiais UFS e DEC
      \noindent
      \begin{minipage}[c]{0.15\textwidth}
        \centering
        \IfFileExists{figuras/logo_ufs.pdf}{%
          \includegraphics[width=1.8cm, keepaspectratio]{figuras/logo_ufs.pdf}%
        }{}%
      \end{minipage}%
      \hfill
      \begin{minipage}[c]{0.68\textwidth}
        \centering
        \fontsize{11}{14.5}\selectfont\bfseries
        \imprimirinstituicao
      \end{minipage}%
      \hfill
      \begin{minipage}[c]{0.15\textwidth}
        \centering
        \IfFileExists{figuras/logo_dec.jpg}{%
          \includegraphics[width=2.0cm, keepaspectratio]{figuras/logo_dec.jpg}%
        }{}%
      \end{minipage}

      \vspace*{3.0cm}

      \begin{center}
        {\large\imprimirautor}

        \vspace*{3.5cm}

        {\bfseries\Large\imprimirtitulo}%
        \abntex@ifnotempty{\imprimirsubtitulo}{%
          {\bfseries\Large:}\\[0.5em]%
          {\normalfont\large\imprimirsubtitulo}%
        }

        \vspace*{\fill}

        {\normalsize\imprimirlocal\par}
        {\normalsize\imprimirdata}
      \end{center}
    \end{SingleSpacing}
  \end{capa}%
}

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% FOLHA DE ROSTO (PADRÃO DEC/CCET/UFS + ABNT NBR 14724)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

\makeatletter
\renewcommand{\folhaderostocontent}{%
  \begin{SingleSpacing}
    \begin{center}
      {\large\imprimirautor}

      \vspace*{4.0cm}

      {\bfseries\Large\imprimirtitulo}%
      \abntex@ifnotempty{\imprimirsubtitulo}{%
        {\bfseries\Large:}\\[0.5em]%
        {\normalfont\large\imprimirsubtitulo}%
      }

      \vspace*{2.5cm}

      \abntex@ifnotempty{\imprimirpreambulo}{%
        \noindent\hspace*{0.42\textwidth}%
        \begin{minipage}{0.56\textwidth}
          \SingleSpacing\normalsize
          \imprimirpreambulo
        \end{minipage}%
      }

      \vspace*{1.2cm}

      \abntex@ifnotempty{\imprimirorientador}{%
        \noindent\hspace*{0.42\textwidth}%
        \begin{minipage}{0.56\textwidth}
          \SingleSpacing\normalsize
          \imprimirorientadorRotulo~\imprimirorientador
          \abntex@ifnotempty{\imprimircoorientador}{%
            \\[0.6em]
            \imprimircoorientadorRotulo~\imprimircoorientador
          }%
        \end{minipage}%
      }

      \vspace*{\fill}

      {\normalsize\imprimirlocal\par}
      {\normalsize\imprimirdata}
    \end{center}
  \end{SingleSpacing}
}
\makeatother

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% UTILITÁRIOS DE FICHA CATALOGRÁFICA, APROVAÇÃO E CABEÇALHO DO RESUMO
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% Caixa exata de 12,5 cm x 7,5 cm na parte inferior do verso da folha de rosto
\newcommand{\caixafichacatalografica}[1]{%
  \begin{fichacatalografica}%
    \vspace*{\fill}%
    \begin{center}%
      {\footnotesize\bfseries Dados Internacionais de Catalogação na Publicação (CIP)\par}
      \vspace{4pt}%
      \setlength{\fboxsep}{0pt}%
      \setlength{\fboxrule}{0.6pt}%
      \fbox{%
        \parbox[c][7.5cm][c]{12.5cm}{%
          \centering
          \begin{minipage}[c][6.8cm][t]{11.5cm}
            \SingleSpacing\footnotesize
            #1
          \end{minipage}%
        }%
      }%
      \par\vspace{4pt}%
      {\scriptsize\itshape Ficha catalográfica preliminar no formato regulamentar DEC/UFS (7,5 cm $\times$ 12,5 cm); códigos Cutter e CDU a serem emitidos pela BICEN/UFS.\par}
    \end{center}%
  \end{fichacatalografica}%
  \clearpage%
}

% Bloco de assinatura com campo de nota para a Folha de Aprovação do DEC-UFS
\newcommand{\assinaturanota}[2]{%
  \vspace{1.0cm}%
  \noindent
  \begin{minipage}[t]{0.72\textwidth}
    \centering
    \rule{\linewidth}{0.5pt}\\[3pt]
    {\SingleSpacing\normalsize #1}
  \end{minipage}%
  \hfill
  \begin{minipage}[t]{0.24\textwidth}
    \centering
    \rule{\linewidth}{0.5pt}\\[3pt]
    {\SingleSpacing\normalsize #2}
  \end{minipage}%
  \par
}

% Cabeçalho padrão DEC acima do Resumo em português
\newcommand{\cabecalhoresumo}{%
  {%
    \SingleSpacing
    \setlength{\parskip}{2pt}%
    \noindent
    {\footnotesize
    \textbf{Linha de pesquisa:} \imprimirlinhadepesquisa\par
    \textbf{Título:} \imprimirtitulo\sehouversubtitulo{: \imprimirsubtitulo}\par
    \textbf{Autor:} \imprimirautor\par
    \textbf{Orientador:} \imprimirorientador\par
    \textbf{Banca Examinadora:} \imprimirbancaexaminadora\par
    }%
    \vspace{2pt}%
    \noindent\rule{\textwidth}{0.4pt}\par
  }%
  \vspace{6pt}%
}

% Cabeçalho padrão DEC equivalente acima do Abstract em inglês
\newcommand{\cabecalhoabstract}[5]{%
  {%
    \SingleSpacing
    \setlength{\parskip}{2pt}%
    \noindent
    {\footnotesize
    \textbf{Research line:} #1\par
    \textbf{Title:} #2\par
    \textbf{Author:} #3\par
    \textbf{Advisor:} #4\par
    \textbf{Examination Committee:} #5\par
    }%
    \vspace{2pt}%
    \noindent\rule{\textwidth}{0.4pt}\par
  }%
  \vspace{6pt}%
}

% Garante espaçamento simples no ambiente resumo (conforme ABNT e DEC-UFS)
\AtBeginEnvironment{resumo}{\SingleSpacing}

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% COMANDOS PARA LISTAS E SUMÁRIO
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

\newcommand{\mostrarlistadeILUSTRACOES}{%
  \pdfbookmark[0]{\listfigurename}{lof}%
  \listoffigures*%
  \cleardoublepage%
}

\newcommand{\mostrarlistadeQUADROS}{%
  \pdfbookmark[0]{\listofquadrosname}{loq}%
  \listofquadros*%
  \cleardoublepage%
}

\newcommand{\mostrarlistadeTABELAS}{%
  \pdfbookmark[0]{\listtablename}{lot}%
  \listoftables*%
  \cleardoublepage%
}

\newcommand{\mostrarlistadeCODIGOS}{%
  \pdfbookmark[0]{\listofcodigosname}{loc}%
  \listofcodigos*%
  \cleardoublepage%
}

\newcommand{\mostrarlistadeALGORITMOS}{%
  \pdfbookmark[0]{Lista de algoritmos}{loa}%
  \listofalgorithms%
  \cleardoublepage%
}

\newcommand{\mostrarSUMARIO}{%
  \pdfbookmark[0]{\contentsname}{toc}%
  \settocdepth{subsection}%
  \tableofcontents*%
  \cleardoublepage%
}
