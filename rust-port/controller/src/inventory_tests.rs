use super::*;

fn card(index: usize, free_gib: u64) -> Found {
    let v = json!({"product": "Card", "pci": format!("0000:{index:02x}:00.0"), "free": free_gib << 30});
    Found::new("hip", index, &v).unwrap()
}

#[test]
fn only_usable_cards_and_the_largest_get_into_the_file() {
    let mut all: Vec<Found> = (0..18).map(|i| card(i, 10 + i as u64)).collect();
    all[17].pci = None;
    all.push(card(18, 5));
    all.push(Found { free_mib: None, ..card(19, 9) });
    let used: Vec<usize> = chosen(&all).iter().map(|f| f.index).collect();
    assert_eq!(used, (1..17).collect::<Vec<_>>());
    assert_eq!(all[0].budget(), Some(8 << 10));
    assert!(all[17].line().ends_with("tells no address, which an offer needs"));
    assert!(chosen(&[]).is_empty());
    assert_eq!(Found::new("hip", 0, &json!({"pci": "x"})), None);
}

#[test]
fn a_missing_card_is_no_news() {
    for why in [
        "the engine's check failed: HIP select: hipErrorInvalidDevice (101)", "CUDA init: CUDA_ERROR_NO_DEVICE (100)",
        "requested Intel DG2, PVC, BMG or LNL GPU with cl_intel_device_attribute_query was not found",
    ] {
        assert_eq!(reason(why), None, "{why}");
    }
    for why in ["CUDA segment kernels need SM61 or newer", "the engine doesn't answer"] {
        assert_eq!(reason(why), Some(why));
    }
}

#[test]
fn host_memory_for_batches_stays_small() {
    assert_eq!([None, Some(4 << 10), Some(32 << 10), Some(1 << 20)].map(waiting), [4096, 1024, 4096, 8192]);
    assert!(memory().is_none_or(|m| m > 256));
}

#[test]
fn a_file_is_never_overwritten() {
    let path = std::env::temp_dir().join(format!("moenet-cards-{}", crate::report::session().unwrap()));
    create(&path, "first").unwrap();
    assert!(create(&path, "second").unwrap_err().to_string().contains("exists already"));
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "first");
    std::fs::remove_file(path).unwrap();
}
