\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{infiniai}[2026/11/03 InfiniAI Lab paper template]
\LoadClassWithOptions{article}

% Layout %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

\RequirePackage[top=2.2cm, bottom=2.6cm, left=2.3cm, right=2.3cm, columnsep=0.65cm,
  footskip=1.1cm]{geometry}
\RequirePackage[tracking=true, kerning=true]{microtype}
\RequirePackage{placeins}
\RequirePackage{hyphenat}
\RequirePackage{setspace}
\RequirePackage{parskip}
\RequirePackage[latin, english]{babel}
\RequirePackage{lipsum}
\RequirePackage{etoolbox}

% Fonts %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Mirrors the lab website: Inter for headings/UI, an elegant serif for reading.
%   Serif  : Libertinus Serif (+ matching math)
%   Sans   : Inter (semibold for headings)
%   Mono   : Inconsolata with straight quotes
\RequirePackage[T1]{fontenc}
\RequirePackage{libertinus}
\RequirePackage{libertinust1math}
% inter.sty overwrites \rmdefault with Inter; keep the serif for body text.
\let\infini@rmdefault\rmdefault
\RequirePackage[semibold, scale=0.92]{inter}
\let\rmdefault\infini@rmdefault
\renewcommand*{\familydefault}{\rmdefault}
\RequirePackage[varqu, varl, scaled=0.95]{zi4}
% Times (URW Nimbus Roman) for the lab name.
\newcommand{\infinitimes}{\fontfamily{ptm}\selectfont}
\newcommand{\infinilabname}{{\infinitimes\bfseries InfiniAI Lab}}

\ifPDFTeX\DisableLigatures[f]{family=sf*}\fi % pdftex-only; guard for other engines
% Inter's Type 1 hyphen carries wide side bearings; tighten it.
\SetExtraKerning[unit=1em]{encoding=T1, family={Inter-LF,Inter-TLF}}{-={-60,-60}}

% Graphics %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

\RequirePackage{graphicx}
\RequirePackage{subcaption}

% Tables %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

\RequirePackage{booktabs}
\RequirePackage{nicematrix}
\RequirePackage{multirow}
\RequirePackage{bm}
\newcommand{\nm}[1]{#1}

% Lab palette (https://www.infini-ai-lab.cmu.edu/) %%%%%%%%%%%%%%%%%%%%%%%%%%%%%
\RequirePackage[most]{tcolorbox}
\RequirePackage{xcolor}
\RequirePackage{colortbl}
\definecolor{infiniblush}{HTML}{F7B7D6}   % gradient start
\definecolor{infinirose}{HTML}{D96FAE}    % --accent
\definecolor{infiniviolet}{HTML}{B76CD9}  % --accent-2
\definecolor{infiniink}{HTML}{1A1320}     % --ink
\definecolor{infinisoft}{HTML}{4A3F55}    % --ink-soft
\definecolor{infinimuted}{HTML}{7A6F88}   % --muted
\definecolor{infiniline}{HTML}{EBE2EE}    % --line
\definecolor{infinitint}{HTML}{FDE7F1}    % --accent-soft
\definecolor{infinibg}{HTML}{FDF7FB}      % --bg-soft
% Darker accents for small text, where the web accents are too light to read.
\definecolor{infinilink}{HTML}{8E3FB3}
\definecolor{infiniberry}{HTML}{B2448A}
% Backwards-compatible names used by older papers.
\colorlet{infinipink}{infinilink}
\colorlet{infinifg}{infinisoft}
\colorlet{commentcolor}{infinilink}

\color{infiniink}

% Pink -> violet gradient bar, as used in the site's navigation underline.
\newcommand{\infinigradientbar}[2]{%
  \tikz[baseline=0pt]\shade[left color=infiniblush, middle color=infinirose,
    right color=infiniviolet] (0,0) rectangle (#1,#2);}

% References %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

\RequirePackage{hyperref}
\hypersetup{
  colorlinks,
  linkcolor=infinilink,
  citecolor=infinilink,
  urlcolor=infinilink
}

\RequirePackage[round,authoryear]{natbib}
\def\bibfont{\small}

% Section and caption format %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

\RequirePackage{titlesec}
\titleformat{\section}
  {\Large\sffamily\bfseries\color{infiniink}}
  {\textcolor{infinirose}{\thesection}}{0.55em}{}
\titleformat{\subsection}
  {\large\sffamily\bfseries\color{infiniink}}
  {\textcolor{infinirose}{\thesubsection}}{0.55em}{}
\titleformat{\subsubsection}
  {\normalsize\sffamily\bfseries\color{infinisoft}}
  {\thesubsubsection}{0.55em}{}
\titleformat{\paragraph}[runin]
  {\normalsize\sffamily\bfseries\color{infiniink}}{\theparagraph}{0.5em}{}
\titlespacing*{\section}{0pt}{1.4em plus 0.4em minus 0.2em}{0.6em plus 0.2em}
\titlespacing*{\subsection}{0pt}{1.1em plus 0.3em minus 0.2em}{0.45em plus 0.1em}
\titlespacing*{\subsubsection}{0pt}{0.9em plus 0.2em minus 0.2em}{0.35em}
\titlespacing*{\paragraph}{0pt}{0.6em plus 0.2em minus 0.1em}{0.8em}

\RequirePackage{caption}
\DeclareCaptionLabelSeparator{custom}{}
\DeclareCaptionFont{infinilabel}{\sffamily\bfseries\color{infiniberry}}
\DeclareCaptionFormat{custom}{{#1 #2}\hspace{0.35em}#3}
\captionsetup{singlelinecheck=false,format=custom,labelsep=custom,font=small,
  labelfont=infinilabel}
\captionsetup[sub]{singlelinecheck=true,format=custom,labelsep=custom,font=small,
  labelfont=infinilabel}

% Running footer %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

\RequirePackage{fancyhdr}
\newcommand{\infinifooter}{%
  \fancyhf{}%
  \renewcommand{\headrulewidth}{0pt}%
  \renewcommand{\footrulewidth}{0pt}%
  \fancyfoot[L]{\raisebox{-0.12cm}{\includegraphics[height=0.42cm]{assets/logoinfiniAI.png}}%
    \hspace{0.15cm}{\color{infinimuted}\small\infinitimes{\bfseries InfiniAI Lab}\,\textperiodcentered\,Carnegie Mellon University}}%
  \fancyfoot[R]{\sffamily\footnotesize\color{infinimuted}\thepage}}
\fancypagestyle{plain}{\infinifooter}
\pagestyle{fancy}
\infinifooter

% Authors, affiliations, infos %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

\renewcommand\addtolist[5][]{
  \begingroup
    \if\relax#3\relax\def\sep{}\else\def\sep{#5}\fi
    \let\protect\@unexpandable@protect
    \xdef#3{\expandafter{#3}\sep #4[#1]{#2}}%
  \endgroup
}

\newcommand\authorlist{}
\newcommand\authorformat[2][]{{\sffamily\bfseries\fontsize{9}{13.5}\selectfont\color{infiniink}#2$^{#1}$}}
\renewcommand\author[2][]{\addtolist[#1]{#2}{\authorlist}{\authorformat}{, }}

\newcommand\affiliationlist{}
\newcommand\affiliationformat[2][]{{\sffamily\small\color{infinisoft}$^{#1}$#2}}
\newcommand\affiliation[2][]{\addtolist[#1]{#2}{\affiliationlist}{\affiliationformat}{, }}

\newcommand\contactlist{}
\newcommand\contactformat[2][]{{\ttfamily\small\color{infinimuted}$^{#1}$#2}}
\newcommand\contact[2][]{\addtolist[#1]{#2}{\contactlist}{\contactformat}{, }}

\newcommand\contributionlist{}
\newcommand\contributionformat[2][]{{\sffamily\footnotesize\color{infinimuted}$^{#1}$#2}}
\newcommand\contribution[2][]{\addtolist[#1]{#2}{\contributionlist}{\contributionformat}{, }}

\newcommand\metadatalist{}
\newcommand\metadataformat[2][]{{\sffamily\small\makebox[5.1em][l]{\bfseries\color{infiniberry}#1}{\color{infinisoft}#2}}}
\newcommand\metadata[2][]{\addtolist[#1]{#2}{\metadatalist}{\metadataformat}{\par}}

\renewcommand{\abstract}[1]{\def\abstractlist{{\color{infinisoft} #1}}}
\newcommand{\email}[1]{\href{mailto:#1}{\texttt{#1}}}

\renewcommand\date[1]{\metadata[Date]{#1}}
\newcommand\correspondence[1]{\metadata[Correspondence]{#1}}

% The part before the first colon (the system name) takes the lab accent.
\def\infini@splittitle#1:#2\@nil{%
  \ifx\relax#2\relax#1%
  \else{\color{infiniberry}#1:}\infini@striptitle#2\@nil\fi}
\def\infini@striptitle#1:\@nil{#1}
\renewcommand{\title}[1]{\newcommand{\titlelist}{%
  {\sffamily\bfseries\fontsize{22}{28}\selectfont\color{infiniink}%
   \textls[-15]{\infini@splittitle#1:\@nil}}}}

% Small uppercase label in the lab accent, like the site's section eyebrows.
\newcommand{\infinieyebrow}[1]{%
  {\sffamily\bfseries\scriptsize\color{infiniberry}\textls[120]{\MakeUppercase{#1}}}}

% Switch to appendix lettering (A, B, ...) and make cleveref say
% "Appendix A" instead of "Section A" for \Cref/\cref to appendix sections.
% \crefalias is robust across TeX Live versions (older cleveref otherwise
% defaults appendix \section references to "Section").
\newcommand{\beginappendix}{%
  \appendix
  \crefalias{section}{appendix}%
  \crefalias{subsection}{appendix}%
  \crefalias{subsubsection}{appendix}%
  {\sffamily\bfseries\fontsize{22}{28}\selectfont\color{infiniink}Appendix\par}%
  \vskip 0.25cm
  \infinigradientbar{2.2cm}{0.09cm}\par
  \vskip 0.4cm}

% Titlebox %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

\newcommand{\mymaketitle}{%
  \begin{tcolorbox}[
      enhanced, frame hidden, arc=14pt, before skip=0pt,
      colback=infinibg,
      left=0.75cm, right=0.75cm, top=0.85cm, bottom=0.6cm,
      grow to left by=1.5pt, grow to right by=1.5pt,
      borderline={0.6pt}{0pt}{infiniline},
      overlay={%
        % Gradient band across the top edge, clipped to the rounded corners.
        \begin{tcbclipinterior}
          \shade[left color=infiniblush, middle color=infinirose, right color=infiniviolet]
            (frame.north west) rectangle ([yshift=-0.14cm]frame.north east);
        \end{tcbclipinterior}
        % Lab mark, top right.
        \node[anchor=north east, inner sep=0pt, xshift=-0.75cm, yshift=-0.55cm]
          at (frame.north east) {%
            \sffamily\footnotesize\color{infinisoft}%
            \raisebox{-0.17cm}{\includegraphics[height=0.55cm]{assets/logoinfiniAI.png}}%
            \hspace{0.12cm}{\normalsize\infinilabname}};}]
    \setlength{\parindent}{0pt}
    \setlength{\parskip}{0.2cm}
    {
      \setlength{\parskip}{0.12cm}
      \raggedright
      \vskip 0.35cm
      \nohyphens{\titlelist\par}
      \vskip 0.25cm
      %
      \authorlist\par
      \vskip 0.05cm
      %
      \affiliationlist\par
      \contactlist\par
      \contributionlist\par
    }
    %
    \vskip 0.15cm
    {\color{infiniline}\rule{\linewidth}{0.6pt}}\par
    \vskip 0.05cm
    \infinieyebrow{Abstract}\par
    \vskip -0.1cm
    {\small\setstretch{1.08}\abstractlist\par}
    %
    {
      \setlength{\parskip}{0.1cm}
      \ifdefempty{\metadatalist}{}{\vskip 0.1cm\metadatalist\par}
    }
  \end{tcolorbox}
  \FloatBarrier
}

\if@twocolumn%
\renewcommand{\maketitle}{
\twocolumn[%
  \mymaketitle
  \vskip 0.38cm
]
}%
\else%
\renewcommand{\maketitle}{
  \mymaketitle
  \vskip 0.2cm
}%
\fi
\tcbset{
    myquote/.style={
        enhanced,
        colback=infinibg,
        colframe=infinirose,
        fonttitle=\sffamily\bfseries,
        coltitle=infiniink,
        boxrule=0pt,
        leftrule=2.5pt,
        sharp corners,
        left=2mm,
        right=1mm,
        top=1mm,
        bottom=1mm
    }
}
