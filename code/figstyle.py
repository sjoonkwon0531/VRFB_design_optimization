"""Shared figure style: Archivo Narrow (open, Arial-Narrow-class; OFL) with DejaVu Sans Condensed glyph fallback for Greek/superscripts."""
import os, glob, matplotlib, matplotlib.font_manager as fm
HERE=os.path.dirname(os.path.abspath(__file__))
for f in glob.glob(os.path.join(HERE,'fonts','*.ttf')): fm.fontManager.addfont(f)
FAMILY=['Archivo Narrow','DejaVu Sans']
def apply(base=12):
    matplotlib.rcParams.update({'font.family':FAMILY,'font.size':base,'axes.unicode_minus':False,
        'axes.labelsize':base+1,'xtick.labelsize':base-1,'ytick.labelsize':base-1,'legend.fontsize':base-1,
        'mathtext.fontset':'custom','mathtext.rm':'Archivo Narrow','mathtext.it':'Archivo Narrow:italic','mathtext.bf':'Archivo Narrow:bold',
        'mathtext.fallback':'stixsans'})
