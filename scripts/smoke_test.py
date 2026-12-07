"""Check conditional flow, coarsening and placement I/O on a tiny Bookshelf design."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from src.bookshelf.cluster import cluster_design
from src.bookshelf.parser import read_bookshelf, write_pl
from src.data.gen_synth import generate
from src.eval.legalize import legalize
from src.eval.row_geometry import validate_rows
from src.models.flow_matching import PlacementFlow, flow_loss, initial_positions, sample
from src.uncluster.expand import expand


def main():
    torch.set_num_threads(1)
    torch.manual_seed(7)
    graph = generate(1, 1)["train"][0]
    assert graph["optimum_known"] and graph["reference_hpwl"] == len(graph["net_degree"])
    model = PlacementFlow()
    generator = torch.Generator().manual_seed(7)
    optimizer = torch.optim.AdamW(model.parameters())
    loss = flow_loss(model, graph, generator)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    optimizer.step()
    mask = ~graph["movable_mask"]
    assert torch.equal(initial_positions(graph, generator)[mask], graph["fixed_xy"][mask])
    assert torch.equal(sample(model, graph, generator, steps=3)[mask], graph["fixed_xy"][mask])

    with TemporaryDirectory() as directory:
        root = Path(directory)
        source = {
            "tiny.aux": b"RowBasedPlacement : tiny.nodes tiny.nets tiny.wts tiny.pl tiny.scl\n",
            "tiny.nodes": b"UCLA nodes 1.0\nNumNodes : 3\nNumTerminals : 1\na 2 12\nb 4 12\nf 2 12 terminal\n",
            "tiny.nets": b"UCLA nets 1.0\nNumNets : 1\nNumPins : 3\nNetDegree : 3 n0\na I : 1 0\nb O : 0 0\nf I : -1 2\n",
            "tiny.wts": b"UCLA wts 1.0\n",
            "tiny.pl": b"UCLA pl 1.0\r\na 0 0 : N\r\nb 4 0 : N\r\nf\t8.00 0 : N /FIXED\r\n",
            "tiny.scl": (b"UCLA scl 1.0\nNumRows : 1\nCoreRow Horizontal\nCoordinate : 0\nHeight : 12\n"
                         b"Sitewidth : 1\nSitespacing : 1\nSiteorient : N\nSitesymmetry : Y\n"
                         b"SubrowOrigin : 0 NumSites : 20\nEnd\n"),
        }
        for name, contents in source.items():
            (root / name).write_bytes(contents)
        aux = root / "tiny.aux"
        design = read_bookshelf(aux)
        coarse, mapping = cluster_design(design, standard_clusters=2)
        centers = sample(model, coarse, generator, steps=2)
        proposed = expand(design, mapping, centers.numpy())
        legal = legalize(design, proposed)
        assert not validate_rows(design, legal)
        off_site = legal.copy()
        off_site[0, 0] += 0.25
        assert validate_rows(design, off_site)
        output = root / "solution.pl"
        write_pl(design, legal, output)
        assert b"f\t8.00 0 : N /FIXED\r\n" in output.read_bytes()
        output.replace(root / "tiny.pl")
        result = read_bookshelf(aux)
        assert np.array_equal(result.xy_ll, legal)
        order = np.argsort(legal[:, 0])
        assert np.all(legal[order[:-1], 0] + result.size[order[:-1], 0] <= legal[order[1:], 0])
    print("Smoke OK: PEKO data, CFM gradients and fixed nodes, Euler, coarsening, CPU LG and Bookshelf I/O")


if __name__ == "__main__":
    main()
