"""Plain names and search words for each code, so someone who is not a certified coder can find and read them.

The plain names are short paraphrases for clinical staff (not official CPT text). The search words are the
terms people type: procedure names (ACDF, TLIF), body regions (neck, low back), and hardware (screws, plate).
"""

CODE_INFO = {
    "22551": ("Neck fusion from the front (ACDF), first level", "acdf anterior cervical discectomy fusion neck arthrodesis"),
    "22552": ("Each extra ACDF level", "acdf anterior cervical discectomy fusion neck additional level"),
    "22558": ("Low back fusion from the front (ALIF), first level", "alif xlif llif anterior lumbar interbody fusion low back"),
    "22585": ("Each extra front fusion level (with 22558)", "alif anterior lumbar interbody fusion additional level"),
    "22600": ("Neck fusion from the back, first level", "posterior cervical fusion neck arthrodesis"),
    "22612": ("Low back fusion from the back (posterolateral), first level", "posterolateral posterior lumbar fusion low back gutter"),
    "22614": ("Each extra level of fusion from the back", "posterolateral posterior fusion additional level"),
    "22630": ("Low back interbody fusion from the back (PLIF/TLIF), first level", "plif tlif posterior lumbar interbody fusion low back"),
    "22632": ("Each extra PLIF/TLIF level (with 22630)", "plif tlif posterior lumbar interbody fusion additional level"),
    "22633": ("TLIF/PLIF plus posterolateral fusion at the same level, first level", "tlif plif posterolateral combined fusion low back"),
    "22634": ("Each extra combined TLIF/PLIF plus posterolateral level", "tlif plif posterolateral combined fusion additional level"),
    "22853": ("Cage or synthetic spacer in the disc space, per level", "cage spacer peek titanium interbody device implant"),
    "22840": ("Screws or rods from the back, one segment (non-segmental)", "pedicle screws rods posterior instrumentation hardware"),
    "22842": ("Screws and rods from the back, 3 to 6 vertebrae", "pedicle screws rods posterior instrumentation hardware"),
    "22843": ("Screws and rods from the back, 7 to 12 vertebrae", "pedicle screws rods posterior instrumentation hardware"),
    "22844": ("Screws and rods from the back, 13 or more vertebrae", "pedicle screws rods posterior instrumentation hardware"),
    "22845": ("Plate on the front of the spine, 2 to 3 vertebrae", "anterior plate screws instrumentation neck hardware"),
    "22846": ("Plate on the front of the spine, 4 to 7 vertebrae", "anterior plate screws instrumentation neck hardware"),
    "22847": ("Plate on the front of the spine, 8 or more vertebrae", "anterior plate screws instrumentation hardware"),
    "63020": ("Neck laminotomy or foraminotomy, one level", "laminotomy hemilaminotomy foraminotomy decompression neck cervical"),
    "63030": ("Low back laminotomy or microdiscectomy, one level", "laminotomy hemilaminotomy microdiscectomy discectomy decompression low back lumbar"),
    "63035": ("Each extra laminotomy level", "laminotomy foraminotomy decompression additional level"),
    "63045": ("Neck laminectomy, one segment", "laminectomy decompression neck cervical stenosis"),
    "63047": ("Low back laminectomy, one segment", "laminectomy decompression low back lumbar stenosis"),
    "63048": ("Each extra laminectomy segment", "laminectomy decompression additional segment"),
    "63056": ("Far-lateral or transpedicular disc removal, low back", "transpedicular far lateral extraforaminal discectomy decompression lumbar"),
    "63057": ("Each extra far-lateral or transpedicular level", "transpedicular far lateral discectomy additional level"),
    "63040": ("Redo neck laminotomy at a previously operated level", "redo revision reexploration recurrent laminotomy neck cervical"),
    "63043": ("Each extra redo neck level", "redo revision reexploration additional level neck"),
    "63042": ("Redo low back laminotomy at a previously operated level", "redo revision reexploration recurrent herniation laminotomy low back lumbar"),
    "63044": ("Each extra redo low back level", "redo revision reexploration additional level low back"),
    "22856": ("Artificial disc replacement in the neck, one level", "artificial disc replacement arthroplasty neck cervical cda"),
    "22858": ("Artificial disc replacement in the neck, second level", "artificial disc replacement arthroplasty neck second level"),
    "22855": ("Removal of an old front plate", "removal hardware anterior plate instrumentation explant"),
}


def plain_name(code: str) -> str:
    return CODE_INFO.get(code, ("", ""))[0]


def search_words(code: str) -> str:
    return CODE_INFO.get(code, ("", ""))[1]
