from vem_t import convergence_study, make_mesh, plot_mesh

if __name__ == "__main__":
    plot_mesh(make_mesh("hexagon", 8), "outputs/hexagon_mesh.png")
    convergence_study("hexagon", (8,16,32,64), output_csv="outputs/hexagon.csv", progress=True)
