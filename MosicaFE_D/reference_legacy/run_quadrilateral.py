from vem_t import convergence_study, make_mesh, plot_mesh

plot_mesh(make_mesh("quadrilateral", 8), "outputs/quadrilateral_mesh.png")
convergence_study("quadrilateral", (8, 16,32), output_csv="outputs/quadrilateral.csv")
