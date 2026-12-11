import re
import os

with open("complete_mathematics_guide.tex", "r") as f:
    full_tex = f.read()

# Extract preamble
preamble_match = re.search(r'(.*?\\begin\{document\})', full_tex, re.DOTALL)
preamble = preamble_match.group(1) if preamble_match else ""

# Extract sections
# We'll split by \section{
parts = re.split(r'\\section\{', full_tex)
sections = {"preamble": parts[0]}

for part in parts[1:]:
    # Find the end of the section title
    title_end = part.find("}")
    title = part[:title_end]
    content = "\\section{" + part
    sections[title.strip()] = content

def build_guide(filename, title, role_intro, selected_sections):
    doc = preamble.replace("Complete Mathematical Foundations \& Derivations Guide", title)
    doc += "\n\\maketitle\n\\tableofcontents\n\\newpage\n\n"
    doc += role_intro + "\n\n"
    
    for sec_title in selected_sections:
        # find matching section
        for k, v in sections.items():
            if sec_title in k:
                doc += v + "\n"
    
    doc += "\\end{document}\n"
    
    with open(filename, "w") as f:
        f.write(doc)

# Define the specific intro contents
intro_project = r"""\section*{Role Focus: The Grand Synthesis}
As the Project Lead (First Author), your mathematical responsibility is not just understanding isolated parts, but synthesizing how Cellular Topology, Forman-Ricci Geometry, and Graph Neural Networks integrate to solve over-squashing. You must understand the entire pipeline.
"""

intro_experimental = r"""\section*{Role Focus: Experimental Validation \& Optimization}
As the Experimental Lead (2nd Author), your role is heavily grounded in calculus, statistics, linear algebra, and network evaluation. You must understand how the loss surface is navigated, how over-squashing is quantified via metrics like Effective Resistance and Long-Range Dependency, and how the neural message passing is implemented.
"""

intro_algorithm = r"""\section*{Role Focus: Topology and Geometry Validation}
As the Algorithm Reviewer (3rd Author), your job is to enforce mathematical rigor in the code. You validate the cellular structures, the Hodge Laplacians, and the Ricci flow convergence. You must deeply understand the continuous and discrete geometry underlying the graph surgery.
"""

intro_viz = r"""\section*{Role Focus: Dimensionality Reduction and Layouts}
As the Visualization Lead (4th Author), you must transform highly abstract N-dimensional data and non-Euclidean graph topologies into visually coherent 2D plots for the paper and poster. You rely heavily on understanding the curvature values to color graphs correctly and working through numerical examples to build robust drawing algorithms.
"""

intro_lit = r"""\section*{Role Focus: Literature Translation and Notation}
As the Literature and Logistics Lead (5th Author), you must read competing papers (like standard Graph Convolutional Networks, or other rewriting schemes) and mathematically map their notation into our standard variables. You must understand the baseline GNNs perfectly to contrast them with our method, and grasp the core homology concepts.
"""

# Build the 5 files
build_guide("math_guide_project_lead.tex", 
            "Project Lead: Master Mathematics Guide", 
            intro_project, 
            ["Introduction", "The Over-Squashing Problem", "Cell Complexes", "Homology", "Hodge Theory", "Forman-Ricci Curvature", "Effective Resistance", "The BP-CFRF Algorithm", "Cellular Neural Networks", "Complete Step-by-Step", "Comprehensive Master Table"])

build_guide("math_guide_experimental_lead.tex", 
            "Experimental Lead: Advanced Mathematics Guide", 
            intro_experimental, 
            ["Introduction", "The Over-Squashing Problem", "Effective Resistance", "Cellular Neural Networks", "Comprehensive Master Table"])

build_guide("math_guide_algorithm_reviewer.tex", 
            "Algorithm Reviewer: Advanced Mathematics Guide", 
            intro_algorithm, 
            ["Introduction", "Cell Complexes", "Homology", "Hodge Theory", "Forman-Ricci Curvature", "The BP-CFRF Algorithm", "Complete Step-by-Step", "Comprehensive Master Table"])

build_guide("math_guide_visualization_lead.tex", 
            "Visualization Lead: Advanced Mathematics Guide", 
            intro_viz, 
            ["Introduction", "Forman-Ricci Curvature", "Effective Resistance", "Complete Step-by-Step", "Comprehensive Master Table"])

build_guide("math_guide_literature_lead.tex", 
            "Literature Lead: Advanced Mathematics Guide", 
            intro_lit, 
            ["Introduction", "The Over-Squashing Problem", "Homology", "Summary", "Comprehensive Master Table"])

print("Successfully generated all 5 expanded LaTeX files.")
