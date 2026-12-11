from nightsight.evaluate import write_subset_yamls


def test_day_night_split_uses_brightness_threshold(tmp_path):
    (tmp_path / "rgb").mkdir()
    (tmp_path / "meta.csv").write_text(
        "id,split,brightness,n_rgb,n_ir,params\n"
        "00001,test,10.0,1,1,{}\n"
        "00002,test,59.9,1,1,{}\n"
        "00003,test,60.0,1,1,{}\n"
        "00004,train,90.0,1,1,{}\n"
    )
    yamls = write_subset_yamls(tmp_path)
    read = lambda n: (tmp_path / "rgb" / f"test_{n}.txt").read_text().split()  # noqa: E731
    assert read("all") == ["./images/test/00001.jpg", "./images/test/00002.jpg", "./images/test/00003.jpg"]
    assert read("night") == ["./images/test/00001.jpg", "./images/test/00002.jpg"]
    assert read("day") == ["./images/test/00003.jpg"]
    assert "test: test_night.txt" in yamls["night"][0].read_text()
    assert yamls["night"][1] == 2 and yamls["day"][1] == 1


def test_val_split_lists(tmp_path):
    (tmp_path / "rgb").mkdir()
    (tmp_path / "meta.csv").write_text("id,split,brightness,n_rgb,n_ir,params\n00007,val,5.0,1,1,{}\n00008,test,5.0,1,1,{}\n")
    yamls = write_subset_yamls(tmp_path, split="val")
    assert (tmp_path / "rgb" / "val_night.txt").read_text().split() == ["./images/val/00007.jpg"]
    assert yamls["all"][1] == 1
