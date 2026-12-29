#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use scrim_core::Error;
use scrim_gltf::{GltfImportConfig, MAX_DECOMPRESSED_IMAGE_BYTES, load_glb_bytes, load_gltf_bytes};
use scrim_render_ir::TextureColorSpace;
use serde_json::json;

// Real ITU-T T.81 JPEG fixtures generated deterministically from known RGB / Grayscale
// test patterns across Baseline 4:4:4 / 4:2:2 / 4:2:0 / Grayscale, Progressive 4:2:0 /
// Grayscale, Restart Markers (DRI/RST0..RST6), and unsupported 4-component CMYK.
const TINY_4X4_RGB_HEX: &str = concat!(
    "ffd8ffe000104a46494600010100000100010000ffdb0043000201010101010201010102020202020403020202020504",
    "040304060506060605060606070908060709070606080b08090a0a0a0a0a06080b0c0b0a0c090a0a0affdb0043010202",
    "02020202050303050a0706070a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a",
    "0a0a0a0a0a0a0a0a0a0a0a0a0a0affc00011080004000403011100021101031101ffc4001f0000010501010101010100",
    "000000000000000102030405060708090a0bffc400b5100002010303020403050504040000017d010203000411051221",
    "31410613516107227114328191a1082342b1c11552d1f02433627282090a161718191a25262728292a3435363738393a",
    "434445464748494a535455565758595a636465666768696a737475767778797a838485868788898a9293949596979899",
    "9aa2a3a4a5a6a7a8a9aab2b3b4b5b6b7b8b9bac2c3c4c5c6c7c8c9cad2d3d4d5d6d7d8d9dae1e2e3e4e5e6e7e8e9eaf1",
    "f2f3f4f5f6f7f8f9faffc4001f0100030101010101010101010000000000000102030405060708090a0bffc400b51100",
    "020102040403040705040400010277000102031104052131061241510761711322328108144291a1b1c109233352f015",
    "6272d10a162434e125f11718191a262728292a35363738393a434445464748494a535455565758595a63646566676869",
    "6a737475767778797a82838485868788898a92939495969798999aa2a3a4a5a6a7a8a9aab2b3b4b5b6b7b8b9bac2c3c4",
    "c5c6c7c8c9cad2d3d4d5d6d7d8d9dae2e3e4e5e6e7e8e9eaf2f3f4f5f6f7f8f9faffda000c03010002110311003f00f2",
    "7f007ecf9f0c2d7c310430e87851d06e1e83dab9389b8e788f29cde786c355b416cb5ff3feb6564925f13c359ee65532",
    "884a53d4ffd9",
);

const TINY_4X4_GRAY_HEX: &str = concat!(
    "ffd8ffe000104a46494600010100000100010000ffdb0043000201010101010201010102020202020403020202020504",
    "040304060506060605060606070908060709070606080b08090a0a0a0a0a06080b0c0b0a0c090a0a0affc0000b080004",
    "000401011100ffc4001f0000010501010101010100000000000000000102030405060708090a0bffc400b51000020103",
    "03020403050504040000017d01020300041105122131410613516107227114328191a1082342b1c11552d1f024336272",
    "82090a161718191a25262728292a3435363738393a434445464748494a535455565758595a636465666768696a737475",
    "767778797a838485868788898a92939495969798999aa2a3a4a5a6a7a8a9aab2b3b4b5b6b7b8b9bac2c3c4c5c6c7c8c9",
    "cad2d3d4d5d6d7d8d9dae1e2e3e4e5e6e7e8e9eaf1f2f3f4f5f6f7f8f9faffda0008010100003f00f23f807fb2bfc18f",
    "f856763ff14d7aff0010f41ed5ffd9",
);

const BASE_444_13X9_HEX: &str = concat!(
    "ffd8ffe000104a46494600010100000100010000ffdb0043000302020202020302020203030303040604040404040806",
    "06050609080a0a090809090a0c0f0c0a0b0e0b09090d110d0e0f101011100a0c12131210130f101010ffdb0043010303",
    "0304030408040408100b090b101010101010101010101010101010101010101010101010101010101010101010101010",
    "1010101010101010101010101010ffc00011080009000d03011100021101031101ffc4001f0000010501010101010100",
    "000000000000000102030405060708090a0bffc400b5100002010303020403050504040000017d010203000411051221",
    "31410613516107227114328191a1082342b1c11552d1f02433627282090a161718191a25262728292a3435363738393a",
    "434445464748494a535455565758595a636465666768696a737475767778797a838485868788898a9293949596979899",
    "9aa2a3a4a5a6a7a8a9aab2b3b4b5b6b7b8b9bac2c3c4c5c6c7c8c9cad2d3d4d5d6d7d8d9dae1e2e3e4e5e6e7e8e9eaf1",
    "f2f3f4f5f6f7f8f9faffc4001f0100030101010101010101010000000000000102030405060708090a0bffc400b51100",
    "020102040403040705040400010277000102031104052131061241510761711322328108144291a1b1c109233352f015",
    "6272d10a162434e125f11718191a262728292a35363738393a434445464748494a535455565758595a63646566676869",
    "6a737475767778797a82838485868788898a92939495969798999aa2a3a4a5a6a7a8a9aab2b3b4b5b6b7b8b9bac2c3c4",
    "c5c6c7c8c9cad2d3d4d5d6d7d8d9dae2e3e4e5e6e7e8e9eaf2f3f4f5f6f7f8f9faffda000c03010002110311003f00d4",
    "f02fc12f017812f2db4ef14f89740d22ee6896648350d421b690464901c2bb02ca48619e9953e9c7a19b714e63914255",
    "7074a75a2ddaf18c9aa6d6b6ba52e672e65a69cbe5f67cbf0df36cdb3ca6ab6030f52ac53b37084a4afa3b5e29a4d269",
    "dbcd77d793f16788bf66cd47c67ae43ab78ff6dc69d7474e775d2af6e236683f76de5b451346537ab1564255836eef5f",
    "39972c466981a38ae25fdce326b9a752dcceb737c17a70b4693a74d420d72a6faeb1697cff001b6178d33ee24c5e2309",
    "859ba306a9c233a94e2e1c91519251954bc53a8a72e56935ccdca2a4da3c4fe1c7fc870ffdb3ff00d016befbc55ff92e",
    "f1bff70bff004cd33fb23c3dff0075a7fd75641f0f7fe4083f0afaac07f0cfe5ac8ffdd8ffd9",
);

const BASE_422_17X11_HEX: &str = concat!(
    "ffd8ffe000104a46494600010100000100010000ffdb0043000302020302020303030304030304050805050404050a07",
    "0706080c0a0c0c0b0a0b0b0d0e12100d0e110e0b0b1016101113141515150c0f171816141812141514ffdb0043010304",
    "0405040509050509140d0b0d141414141414141414141414141414141414141414141414141414141414141414141414",
    "1414141414141414141414141414ffc0001108000b001103012100021101031101ffc4001f0000010501010101010100",
    "000000000000000102030405060708090a0bffc400b5100002010303020403050504040000017d010203000411051221",
    "31410613516107227114328191a1082342b1c11552d1f02433627282090a161718191a25262728292a3435363738393a",
    "434445464748494a535455565758595a636465666768696a737475767778797a838485868788898a9293949596979899",
    "9aa2a3a4a5a6a7a8a9aab2b3b4b5b6b7b8b9bac2c3c4c5c6c7c8c9cad2d3d4d5d6d7d8d9dae1e2e3e4e5e6e7e8e9eaf1",
    "f2f3f4f5f6f7f8f9faffc4001f0100030101010101010101010000000000000102030405060708090a0bffc400b51100",
    "020102040403040705040400010277000102031104052131061241510761711322328108144291a1b1c109233352f015",
    "6272d10a162434e125f11718191a262728292a35363738393a434445464748494a535455565758595a63646566676869",
    "6a737475767778797a82838485868788898a92939495969798999aa2a3a4a5a6a7a8a9aab2b3b4b5b6b7b8b9bac2c3c4",
    "c5c6c7c8c9cad2d3d4d5d6d7d8d9dae2e3e4e5e6e7e8e9eaf2f3f4f5f6f7f8f9faffda000c03010002110311003f00d4",
    "f02fc12f0b7812f2dad35cd6748d22ee48c4ab06a17b15bc81324060aec09048233ea0fa7181ab789be14ddf8f35edba",
    "e4ba8eaba748f6896d6f653c9f687846d6485f6f9382cac55b7856dd9c8c93596618acd734c4bcae8526e2a2f924fdd4",
    "eb49af64d3764f79d2ddc7def6925a23c68d4cef35c8b071c1d1972d4a917ccfdd83828cafac9ae6d5c6568dde8751ff",
    "000b37e18ffd0175effc07b5ff00e48a2bea3fb2b09ff436c27fe0e5fe47dd7fa99c43ff003f69fdf53ff959e63f0b3c",
    "33a5cb656378f6511b8973bdf1d70401c74e95a5f05fc33a5ae316510dbb31c74cd7061b175ffb4ead6e77cd5214aa49",
    "f79d4a52a937e579eb65a2d924b42f88b1157932a5cdb3aabee7491eb5ff0008ae91ff003e10fe5457f2e5d9f73f5baf",
    "fcccffd9",
);

const BASE_420_17X11_HEX: &str = concat!(
    "ffd8ffe000104a46494600010100000100010000ffdb0043000302020302020303030304030304050805050404050a07",
    "0706080c0a0c0c0b0a0b0b0d0e12100d0e110e0b0b1016101113141515150c0f171816141812141514ffdb0043010304",
    "0405040509050509140d0b0d141414141414141414141414141414141414141414141414141414141414141414141414",
    "1414141414141414141414141414ffc0001108000b001103012200021101031101ffc4001f0000010501010101010100",
    "000000000000000102030405060708090a0bffc400b5100002010303020403050504040000017d010203000411051221",
    "31410613516107227114328191a1082342b1c11552d1f02433627282090a161718191a25262728292a3435363738393a",
    "434445464748494a535455565758595a636465666768696a737475767778797a838485868788898a9293949596979899",
    "9aa2a3a4a5a6a7a8a9aab2b3b4b5b6b7b8b9bac2c3c4c5c6c7c8c9cad2d3d4d5d6d7d8d9dae1e2e3e4e5e6e7e8e9eaf1",
    "f2f3f4f5f6f7f8f9faffc4001f0100030101010101010101010000000000000102030405060708090a0bffc400b51100",
    "020102040403040705040400010277000102031104052131061241510761711322328108144291a1b1c109233352f015",
    "6272d10a162434e125f11718191a262728292a35363738393a434445464748494a535455565758595a63646566676869",
    "6a737475767778797a82838485868788898a92939495969798999aa2a3a4a5a6a7a8a9aab2b3b4b5b6b7b8b9bac2c3c4",
    "c5c6c7c8c9cad2d3d4d5d6d7d8d9dae2e3e4e5e6e7e8e9eaf2f3f4f5f6f7f8f9faffda000c03010002110311003f00d4",
    "f02fc12f0b7812f2dad35cd6748d22ee48c4ab06a17b15bc81324060aec09048233ea0fa7181ab789be14ddf8f35edba",
    "e4ba8eaba748f6896d6f653c9f687846d6485f6f9382cac55b7856dd9c8c935ccfc2cf0ce972d958de3d9446e25cef7c",
    "75c10071d3a5697c17f0ce96b8c594436ecc71d335d13a5fda18e9d0c4579fb1e48b8c5597bb522ea292bdf96aa8c747",
    "792836e29ce9b717b66196470997e5d83c4e22a4f9e529371e586b4ecad66a4dc5f3ed75b27bedde7fc2cdf863ff0040",
    "5d7bff0001ed7ff9228adeff00845748ff009f087f2a2be07fd79c3ffd00affc192ff23ee7fb0b28ed53ff00033fffd9",
);

const GRAY_13X9_HEX: &str = concat!(
    "ffd8ffe000104a46494600010100000100010000ffdb0043000302020202020302020203030303040604040404040806",
    "06050609080a0a090809090a0c0f0c0a0b0e0b09090d110d0e0f101011100a0c12131210130f101010ffc0000b080009",
    "000d01011100ffc4001f0000010501010101010100000000000000000102030405060708090a0bffc400b51000020103",
    "03020403050504040000017d01020300041105122131410613516107227114328191a1082342b1c11552d1f024336272",
    "82090a161718191a25262728292a3435363738393a434445464748494a535455565758595a636465666768696a737475",
    "767778797a838485868788898a92939495969798999aa2a3a4a5a6a7a8a9aab2b3b4b5b6b7b8b9bac2c3c4c5c6c7c8c9",
    "cad2d3d4d5d6d7d8d9dae1e2e3e4e5e6e7e8e9eaf1f2f3f4f5f6f7f8f9faffda0008010100003f00ddf861f00fe1c7c1",
    "bf0aa78dbe296bda5786745b7cafda7509447e748b1bc9e4c29f7e698a472158a30d23ed21549e2b88f14fed65f1dbc6",
    "d25bff00c33ee95ff0ae7c37a7f9b1afda6c6cf52bed53321f2e69fcf85e38311aa6218b76d669332ca0a6ce87fe0a6b",
    "ff003423fee63ffdc6552f845ff22caffc07f91affd9",
);

const PROG_420_17X11_HEX: &str = concat!(
    "ffd8ffe000104a46494600010100000100010000ffdb0043000302020302020303030304030304050805050404050a07",
    "0706080c0a0c0c0b0a0b0b0d0e12100d0e110e0b0b1016101113141515150c0f171816141812141514ffdb0043010304",
    "0405040509050509140d0b0d141414141414141414141414141414141414141414141414141414141414141414141414",
    "1414141414141414141414141414ffc2001108000b001103012200021101031101ffc400160001010100000000000000",
    "000000000000040500ffc400160101010100000000000000000000000000050203ffda000c0301000210031000000154",
    "f989d2ef67e01cffc4001b10000203000300000000000000000000000405000203011415ffda00080101000105020520",
    "a0df525558ff004d6456365cd128d94eae53ffc4001e1100010304030000000000000000000000010304210002119114",
    "3262ffda0008010301013f0170d824ddba2a2971c926303aee26b82d3d6ebfffc4002011000102050500000000000000",
    "00000000010211000312216114153153a2ffda0008010201013f0129d44f2898b343061850a9f0a6196e2e9b46f92fa3",
    "d18fffc400201000020202010501000000000000000000010200031112322333415192d2ffda0008010100063f0255be",
    "eaaa62338b1c2997f5cd96d675d5509db1ebc4ecdff2bfa88fa0d8ce027013ffc4001b10010100030003000000000000",
    "000000000111001041215161ffda0008010100013f21924e241ee2e4f500d13c51cec636374e9c5d0705f09aff00ffda",
    "000c0301000200030000001073dfffc400191101010100030000000000000000000000011131004161ffda0008010301",
    "013f10aaa61d3048895d6983b9e7c7ffc4001a1101010002030000000000000000000000011121610031f0ffda000801",
    "0201013f10ef368219005b1c0d0d42cad4f1ae7fffc4001c100100030002030000000000000000000001112131005110",
    "41f1ffda0008010100013f101dbc2b2680128a24f63d55087bd97a28a20d89257c4066796bd840acce4041e3593cf8dc",
    "ffd9",
);

const PROG_GRAY_13X9_HEX: &str = concat!(
    "ffd8ffe000104a46494600010100000100010000ffdb0043000302020302020303030304030304050805050404050a07",
    "0706080c0a0c0c0b0a0b0b0d0e12100d0e110e0b0b1016101113141515150c0f171816141812141514ffc2000b080009",
    "000d01011100ffc400160001010100000000000000000000000000050304ffda0008010100000001dc2211ffc4001a10",
    "0002020300000000000000000000000004050001060734ffda0008010100010502588034c295963336f66c51cdffc400",
    "27100001020305090000000000000000000001020304112100051531611014224142517183c3ffda0008010100063f02",
    "de635d6e1991d4e1cf9c87734cac9c2918743226389295adcd4cc53c0d6a6d717bbe7b3fffc4001c1000020202030000",
    "000000000000000000011100213151417181ffda0008010100013f2111d270c8a19412064aa13b738394d055682780a3",
    "61f27fffda0008010100000010afffc4001c10000202020300000000000000000000000111002110314161f0ffda0008",
    "010100013f1070a00a2fcccc905a30cd5102f43d6f0a3ac01833d1d4ffd9",
);

const RST_444_32X16_HEX: &str = concat!(
    "ffd8ffe000104a46494600010100000100010000ffdb0043000403030303020403030304040405060a06060505060c08",
    "09070a0e0c0f0e0e0c0d0d0f1116130f1015110d0d131a131517181919190f121b1d1b181d16181918ffdb0043010404",
    "040605060b06060b18100d10181818181818181818181818181818181818181818181818181818181818181818181818",
    "1818181818181818181818181818ffc00011080010002003011100021101031101ffc4001f0000010501010101010100",
    "000000000000000102030405060708090a0bffc400b5100002010303020403050504040000017d010203000411051221",
    "31410613516107227114328191a1082342b1c11552d1f02433627282090a161718191a25262728292a3435363738393a",
    "434445464748494a535455565758595a636465666768696a737475767778797a838485868788898a9293949596979899",
    "9aa2a3a4a5a6a7a8a9aab2b3b4b5b6b7b8b9bac2c3c4c5c6c7c8c9cad2d3d4d5d6d7d8d9dae1e2e3e4e5e6e7e8e9eaf1",
    "f2f3f4f5f6f7f8f9faffc4001f0100030101010101010101010000000000000102030405060708090a0bffc400b51100",
    "020102040403040705040400010277000102031104052131061241510761711322328108144291a1b1c109233352f015",
    "6272d10a162434e125f11718191a262728292a35363738393a434445464748494a535455565758595a63646566676869",
    "6a737475767778797a82838485868788898a92939495969798999aa2a3a4a5a6a7a8a9aab2b3b4b5b6b7b8b9bac2c3c4",
    "c5c6c7c8c9cad2d3d4d5d6d7d8d9dae2e3e4e5e6e7e8e9eaf2f3f4f5f6f7f8f9faffdd00040001ffda000c0301000211",
    "0311003f00bfe19f86de16f0c5e4169ae6b3a469d70e824586f6ea381c2e480c1588241208cfb1f4e3b330cff1996c5c",
    "f0f4e5513d2e936a0d74d13bdefe56fcb8382730c766305530b46738a76bc63292bf6ba5bff99fffd0af7dacfc299fc7",
    "9ab6dd725bdd42c9dad96082d267f3da21b4ac4fb7cac12adb4ee0a77672339af2e8e1338cdb094bf77ff0a1535bb945",
    "7b4beb76aea34fd9d24aead776b5b9969e4e6786cff34e22ab515271a29a82e79457228a517eef33925cfcd2b5afabbc",
    "6eda3fffd1b9e2ef89ba069de1bd334df0f782355bd86fa526e3edaf1da8291ed2002be69605994ff0fddee0f3f4195f",
    "0f626a57a95713888fd552d39537cef5ef6bd16bff000679525fbcd38c721c6d1cae9603118b8c255a57f763ce9c61ab",
    "4dcb91c65cce0d5afb3bb5b3ffd29741f885e2dd296e351b0f07e8b069f0c465104e92cf2a055cb7ce1d031241c7ca31",
    "c0ed9af92c6e4782c9f96954af294e4ed7568a8eba6969b77bf7d2dd368fd070e70c65583c04b178caf525ece3294b97",
    "955d4537a45a767656d65abec7ffd3d2d07e0f2e9fe1bb8d48da2fdba28894de84895fa28207006703fc3b7ce6378a5e",
    "7d5e34b9af98c9fa7b54b7ed4e1ece9aff00b7adfcdb7af478fd64795d6c7b9251845b57bb5ccf48a696ad4a6d27b5af",
    "ba5a9fffd45f09f87fe1be85a77dbae7c57a1c9126dcadadca5c483240e238cb3375ec3819278071ea6658ecd32a9fb3",
    "8d09b72ee9c542de6f47cd7ead5bf2f0f82e8e758da90a50c34d37de2e2bbeae564be6f5db73ffd5a3e21f1afc2fb2f8",
    "8cb6ba7da6abac456f6e911b9b0b5011581625489591b702d82002063ae7207cee0729cdb24c139d59462e6dbb49d9c1",
    "2b6beea9a9297aab76eab9389328cdf3acf64af0a7ec5469eb3e6e66af26fdc524ace4e0d5ef78bbdb63ffd6bfaf7c52",
    "fecff05dcd8e8be00c0bd736f693dcea1b18a8c9def12c79642028640fceec6ec727dfc170e73e2a352be2b9b08b5925",
    "1f8dae8a4dbbd277d1b8fef2d7b7b2f8fa389f21fa86450a3571d6ab59c62d4559a8fc53e56e577a2e46dc6c94d5d5df",
    "29ffd9",
);

const CMYK_8X8_HEX: &str = concat!(
    "ffd8ffee000e41646f626500640000000000ffdb0043000503040404030504040405050506070c08070707070f0b0b09",
    "0c110f1212110f111113161c1713141a1511111821181a1d1d1f1f1f13172224221e241c1e1f1effc000140800080008",
    "044311004d11005911004b1100ffc4001f0000010501010101010100000000000000000102030405060708090a0bffc4",
    "00b5100002010303020403050504040000017d01020300041105122131410613516107227114328191a1082342b1c115",
    "52d1f02433627282090a161718191a25262728292a3435363738393a434445464748494a535455565758595a63646566",
    "6768696a737475767778797a838485868788898a92939495969798999aa2a3a4a5a6a7a8a9aab2b3b4b5b6b7b8b9bac2",
    "c3c4c5c6c7c8c9cad2d3d4d5d6d7d8d9dae1e2e3e4e5e6e7e8e9eaf1f2f3f4f5f6f7f8f9faffda000e0443004d005900",
    "4b00003f00fa6ebd2eadd7d775ffd9",
);

fn decode_hex(s: &str) -> Vec<u8> {
    s.as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| {
            let hi = (pair[0] as char).to_digit(16).unwrap() as u8;
            let lo = (pair[1] as char).to_digit(16).unwrap() as u8;
            (hi << 4) | lo
        })
        .collect()
}

fn encode_base64(input: &[u8]) -> String {
    const ALPHA: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = if chunk.len() > 1 {
            u32::from(chunk[1])
        } else {
            0
        };
        let b2 = if chunk.len() > 2 {
            u32::from(chunk[2])
        } else {
            0
        };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(ALPHA[((n >> 18) & 0x3F) as usize] as char);
        out.push(ALPHA[((n >> 12) & 0x3F) as usize] as char);
        out.push(if chunk.len() > 1 {
            ALPHA[((n >> 6) & 0x3F) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            ALPHA[(n & 0x3F) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn build_glb(doc: &serde_json::Value, bin: &[u8]) -> Vec<u8> {
    let mut json_bytes = serde_json::to_vec(doc).unwrap();
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(0x20);
    }
    let mut bin_padded = bin.to_vec();
    while !bin_padded.len().is_multiple_of(4) {
        bin_padded.push(0x00);
    }
    let total_len = 12
        + 8
        + json_bytes.len()
        + if bin_padded.is_empty() {
            0
        } else {
            8 + bin_padded.len()
        };
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&0x4654_6C67u32.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    out.extend_from_slice(&json_bytes);
    if !bin_padded.is_empty() {
        out.extend_from_slice(&(bin_padded.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x004E_4942u32.to_le_bytes());
        out.extend_from_slice(&bin_padded);
    }
    out
}

fn assert_asset_err<T>(res: Result<T, Error>, ctx: &str) -> Error {
    match res {
        Ok(_) => panic!("expected E-ASSET for {ctx}, got Ok"),
        Err(e) => {
            assert_eq!(e.code, "E-ASSET", "expected E-ASSET for {ctx}, got {e}");
            e
        }
    }
}

fn decode_single_jpeg_glb(
    jpg: &[u8],
    cfg: &GltfImportConfig,
) -> Result<scrim_render_ir::TextureData, Error> {
    let doc = json!({
        "asset": { "version": "2.0" },
        "buffers": [{ "byteLength": jpg.len() }],
        "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": jpg.len() }],
        "images": [{ "bufferView": 0, "mimeType": "image/jpeg" }],
        "textures": [{ "source": 0 }],
        "materials": [{
            "pbrMetallicRoughness": {
                "baseColorTexture": { "index": 0 }
            }
        }]
    });
    let glb = build_glb(&doc, jpg);
    let asset = load_glb_bytes(&glb, cfg)?;
    let key = asset.materials[0]
        .base_color_texture
        .expect("base_color texture key");
    Ok(asset.textures.get(&key).expect("bound texture").clone())
}

fn expected_rgb_source(w: usize, h: usize) -> Vec<[u8; 3]> {
    let mut out = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let r = ((x * 23 + y * 7 + 20) % 256) as u8;
            let g = ((y * 29 + x * 5 + 40) % 256) as u8;
            let b = (((x ^ y) * 19 + 80) % 256) as u8;
            out.push([r, g, b]);
        }
    }
    out
}

fn expected_gray_source(w: usize, h: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            out.push(((x * 17 + y * 23 + 15) % 256) as u8);
        }
    }
    out
}

fn mean_abs_rgb_err(rgba: &[u8], src: &[[u8; 3]]) -> f64 {
    let mut sum = 0u64;
    for (px, exp) in rgba.as_chunks::<4>().0.iter().zip(src.iter()) {
        assert_eq!(px[3], 255, "JPEG alpha must be opaque 255");
        sum += u64::from(px[0].abs_diff(exp[0]));
        sum += u64::from(px[1].abs_diff(exp[1]));
        sum += u64::from(px[2].abs_diff(exp[2]));
    }
    (sum as f64) / ((src.len() * 3) as f64)
}

#[test]
fn decodes_baseline_progressive_grayscale_subsampling_and_restart_markers() {
    let cfg = GltfImportConfig::default();

    struct RgbCase<'a> {
        name: &'a str,
        hex: &'a str,
        w: u32,
        h: u32,
        max_mae: f64,
        ref_first4: [u8; 16],
    }

    let rgb_cases = [
        RgbCase {
            name: "TINY_4X4_RGB",
            hex: TINY_4X4_RGB_HEX,
            w: 4,
            h: 4,
            max_mae: 3.5,
            ref_first4: [
                22, 41, 74, 255, 45, 44, 110, 255, 69, 51, 113, 255, 88, 55, 146, 255,
            ],
        },
        RgbCase {
            name: "BASE_444_13X9",
            hex: BASE_444_13X9_HEX,
            w: 13,
            h: 9,
            max_mae: 5.0,
            ref_first4: [
                19, 42, 84, 255, 38, 45, 97, 255, 71, 47, 135, 255, 81, 60, 127, 255,
            ],
        },
        RgbCase {
            name: "BASE_422_17X11",
            hex: BASE_422_17X11_HEX,
            w: 17,
            h: 11,
            max_mae: 15.0,
            ref_first4: [
                28, 38, 97, 255, 41, 43, 100, 255, 65, 55, 107, 255, 91, 59, 124, 255,
            ],
        },
        RgbCase {
            name: "BASE_420_17X11",
            hex: BASE_420_17X11_HEX,
            w: 17,
            h: 11,
            max_mae: 23.0,
            ref_first4: [
                15, 50, 69, 255, 31, 52, 83, 255, 63, 55, 112, 255, 90, 58, 133, 255,
            ],
        },
        RgbCase {
            name: "PROG_420_17X11",
            hex: PROG_420_17X11_HEX,
            w: 17,
            h: 11,
            max_mae: 23.0,
            ref_first4: [
                15, 50, 69, 255, 31, 52, 83, 255, 63, 55, 112, 255, 90, 58, 133, 255,
            ],
        },
        RgbCase {
            name: "RST_444_32X16",
            hex: RST_444_32X16_HEX,
            w: 32,
            h: 16,
            max_mae: 8.0,
            ref_first4: [
                24, 41, 67, 255, 36, 45, 112, 255, 71, 39, 140, 255, 92, 63, 127, 255,
            ],
        },
    ];

    for case in &rgb_cases {
        let bytes = decode_hex(case.hex);
        let tex = decode_single_jpeg_glb(&bytes, &cfg)
            .unwrap_or_else(|e| panic!("failed decoding {}: {e}", case.name));
        assert_eq!(
            (tex.width(), tex.height()),
            (case.w, case.h),
            "{} dims",
            case.name
        );
        assert_eq!(
            tex.color_space(),
            TextureColorSpace::Srgb,
            "{} srgb",
            case.name
        );
        let src = expected_rgb_source(case.w as usize, case.h as usize);
        let mae = mean_abs_rgb_err(tex.rgba(), &src);
        assert!(
            mae <= case.max_mae,
            "{} mean abs error {mae:.2} exceeded {:.2}",
            case.name,
            case.max_mae
        );
        for (i, (&got, &want)) in tex.rgba()[..16]
            .iter()
            .zip(case.ref_first4.iter())
            .enumerate()
        {
            assert!(
                got.abs_diff(want) <= 2,
                "{} first4 byte[{i}] got {got} vs Pillow {want}",
                case.name
            );
        }
    }

    // Progressive 4:2:0 and Baseline 4:2:0 from the exact same source and quality=90
    // should agree tightly (exact same quantization & subsampling, differing only by
    // libjpeg encoder progressive scan rounding if any).
    let base_420 = decode_single_jpeg_glb(&decode_hex(BASE_420_17X11_HEX), &cfg).unwrap();
    let prog_420 = decode_single_jpeg_glb(&decode_hex(PROG_420_17X11_HEX), &cfg).unwrap();
    assert_eq!(
        base_420.rgba(),
        prog_420.rgba(),
        "progressive SOF2 and baseline SOF0 of identical DCT coefficients must decode bit-identically"
    );

    // Grayscale (baseline and progressive) must expand deterministically to (Y, Y, Y, 255).
    for &(name, hex, w, h, ref_first4) in &[
        (
            "TINY_4X4_GRAY",
            TINY_4X4_GRAY_HEX,
            4u32,
            4u32,
            [15u8, 32, 50, 66],
        ),
        ("GRAY_13X9", GRAY_13X9_HEX, 13, 9, [15, 33, 50, 65]),
        (
            "PROG_GRAY_13X9",
            PROG_GRAY_13X9_HEX,
            13,
            9,
            [18, 29, 52, 64],
        ),
    ] {
        let bytes = decode_hex(hex);
        let tex = decode_single_jpeg_glb(&bytes, &cfg)
            .unwrap_or_else(|e| panic!("failed decoding {name}: {e}"));
        assert_eq!((tex.width(), tex.height()), (w, h), "{name} dims");
        let src = expected_gray_source(w as usize, h as usize);
        let mut sum = 0u64;
        for (px, &exp_y) in tex.rgba().as_chunks::<4>().0.iter().zip(src.iter()) {
            assert_eq!(px[0], px[1], "{name} grayscale R==G");
            assert_eq!(px[1], px[2], "{name} grayscale G==B");
            assert_eq!(px[3], 255, "{name} grayscale A==255");
            sum += u64::from(px[0].abs_diff(exp_y));
        }
        let mae = (sum as f64) / (src.len() as f64);
        assert!(mae <= 3.5, "{name} grayscale MAE {mae:.2} too high");
        for (px_idx, &want_y) in ref_first4.iter().enumerate() {
            let got_y = tex.rgba()[px_idx * 4];
            assert!(
                got_y.abs_diff(want_y) <= 1,
                "{name} gray px[{px_idx}] got {got_y} vs Pillow {want_y}"
            );
        }
    }

    // Extended Sequential (SOF1) shares the exact same 8-bit sequential syntax as SOF0.
    let mut sof1 = decode_hex(TINY_4X4_RGB_HEX);
    let sof0_pos = sof1
        .windows(2)
        .position(|w| w == [0xFF, 0xC0])
        .expect("SOF0 marker");
    sof1[sof0_pos + 1] = 0xC1;
    let base_tiny = decode_single_jpeg_glb(&decode_hex(TINY_4X4_RGB_HEX), &cfg).unwrap();
    let ext_tiny = decode_single_jpeg_glb(&sof1, &cfg).unwrap();
    assert_eq!(base_tiny.rgba(), ext_tiny.rgba());

    // Adobe APP14 transform=0 bypasses YCbCr->RGB matrix and outputs component planes directly.
    let mut app14_rgb = decode_hex(TINY_4X4_RGB_HEX);
    let app14_seg: [u8; 16] = [
        0xFF, 0xEE, 0x00, 0x0E, b'A', b'd', b'o', b'b', b'e', 0x00, 0x64, 0x00, 0x00, 0x00, 0x00,
        0x00,
    ];
    app14_rgb.splice(2..2, app14_seg);
    let direct_rgb = decode_single_jpeg_glb(&app14_rgb, &cfg).unwrap();
    assert_ne!(
        direct_rgb.rgba(),
        base_tiny.rgba(),
        "Adobe APP14 transform=0 must bypass YCbCr conversion"
    );
}

#[test]
fn jpeg_color_spaces_and_all_gltf_uri_transport_modes() {
    let rgb_jpg = decode_hex(TINY_4X4_RGB_HEX);
    let gray_jpg = decode_hex(TINY_4X4_GRAY_HEX);
    let cfg = GltfImportConfig::default();

    // Test GLB bufferView, data:image/jpeg;base64,..., and external URI (both with and without mimeType),
    // mapped across Srgb (baseColor, emissive) and Linear (metallicRoughness, normal, occlusion).
    let mut external = BTreeMap::new();
    external.insert("textures/mr.jpg".to_string(), gray_jpg.clone());
    external.insert("textures/albedo_nomime.jpg".to_string(), rgb_jpg.clone());

    let data_uri = format!("data:image/jpeg;base64,{}", encode_base64(&rgb_jpg));
    let doc = json!({
        "asset": { "version": "2.0" },
        "images": [
            { "uri": data_uri },
            { "uri": "textures/mr.jpg", "mimeType": "image/jpeg" },
            { "uri": "textures/albedo_nomime.jpg" }
        ],
        "textures": [
            { "source": 0 },
            { "source": 1 },
            { "source": 2 }
        ],
        "materials": [
            {
                "name": "pbr_jpeg",
                "alphaMode": "OPAQUE",
                "pbrMetallicRoughness": {
                    "baseColorTexture": { "index": 0 },
                    "metallicRoughnessTexture": { "index": 1 }
                },
                "normalTexture": { "index": 2 },
                "emissiveTexture": { "index": 0 },
                "occlusionTexture": { "index": 1 }
            }
        ]
    });

    let asset = load_gltf_bytes(&serde_json::to_vec(&doc).unwrap(), &external, &cfg).unwrap();
    let mat = &asset.materials[0];

    let base_color_key = mat.base_color_texture.expect("base_color");
    let emissive_key = mat.emissive_texture.expect("emissive");
    let mr_key = mat.metallic_roughness_texture.expect("metallic_roughness");
    let normal_key = mat.normal_texture.expect("normal");

    assert_eq!(
        asset.textures[&base_color_key].color_space(),
        TextureColorSpace::Srgb
    );
    assert_eq!(
        asset.textures[&emissive_key].color_space(),
        TextureColorSpace::Srgb
    );
    assert_eq!(
        asset.textures[&mr_key].color_space(),
        TextureColorSpace::Linear
    );
    assert_eq!(
        asset.textures[&normal_key].color_space(),
        TextureColorSpace::Linear
    );

    // Same decoded JPEG pixels across data: URI (image 0) and external URI without mimeType (image 2).
    assert_eq!(
        asset.textures[&base_color_key].rgba(),
        asset.textures[&normal_key].rgba()
    );
    // Repeated imports are bit-exact identical.
    let asset2 = load_gltf_bytes(&serde_json::to_vec(&doc).unwrap(), &external, &cfg).unwrap();
    assert_eq!(asset.textures, asset2.textures);
}

#[test]
fn jpeg_rejects_oversized_headers_unsupported_modes_mime_mismatches_and_corrupt_streams() {
    let cfg = GltfImportConfig::default();
    let empty = BTreeMap::new();
    let rgb_jpg = decode_hex(TINY_4X4_RGB_HEX);

    // 1. Real 4-component CMYK JPEG rejected with explicit CMYK diagnostic.
    let cmyk = decode_hex(CMYK_8X8_HEX);
    let err = assert_asset_err(decode_single_jpeg_glb(&cmyk, &cfg), "CMYK 4-component JPEG");
    assert!(
        err.message.contains("CMYK"),
        "expected CMYK hint, got: {}",
        err.message
    );

    // 2. Oversized SOF dimensions rejected BEFORE allocating pixel/coefficient memory:
    //    Craft a tiny 29-byte JPEG claiming 16384x16384 (1 GiB RGBA8!) in both SOF0 and SOF2.
    for &(label, sof_marker) in &[("oversized SOF0", 0xC0u8), ("oversized SOF2", 0xC2u8)] {
        let bomb = vec![
            0xFF, 0xD8, // SOI
            0xFF, sof_marker, 0x00, 0x11, // SOF len=17
            8,    // 8-bit
            0x40, 0x00, // height = 16384
            0x40, 0x00, // width = 16384
            3,    // 3 components
            1, 0x22, 0, // Y
            2, 0x11, 1, // Cb
            3, 0x11, 1, // Cr
            0xFF, 0xD9, // EOI
        ];
        assert_asset_err(decode_single_jpeg_glb(&bomb, &cfg), label);
    }

    // 3. Respects config.max_image_dim strictly.
    assert_asset_err(
        decode_single_jpeg_glb(
            &rgb_jpg,
            &GltfImportConfig {
                max_image_dim: 3,
                ..Default::default()
            },
        ),
        "JPEG width/height > max_image_dim",
    );

    // 4. Cumulative MAX_DECOMPRESSED_IMAGE_BYTES budget enforced before allocation:
    //    A valid 4096x4096 SOF0 claims exactly 64 MiB; a second 4x4 JPEG must exceed budget.
    let mut exact_64m_claim = vec![
        0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x0B, 8, 0x10, 0x00, 0x10, 0x00, 1, 1, 0x11, 0, 0xFF, 0xD9,
    ];
    // 4097x4096 > max_image_dim AND > MAX_DECOMPRESSED_IMAGE_BYTES (test 4096x4096 + 1 pixel overflow via 4096x4096 with remaining budget).
    exact_64m_claim[7] = 0x10;
    exact_64m_claim[8] = 0x01; // 4097
    assert_asset_err(
        decode_single_jpeg_glb(&exact_64m_claim, &cfg),
        "4097x4096 exceeds MAX_IMAGE_DIM and MAX_DECOMPRESSED_IMAGE_BYTES",
    );
    // Also verify 4096x4096 + 1 byte over budget directly via 2 images where image[0] is valid 4x4
    // (64 bytes consumed) and image[1] claims 4096x4096 (64 MiB > remaining 64 MiB - 64 bytes).
    let claim_4096 = vec![
        0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x0B, 8, 0x10, 0x00, 0x10, 0x00, 1, 1, 0x11, 0, 0xFF, 0xD9,
    ];
    let mut ext_budget = BTreeMap::new();
    ext_budget.insert("a.jpg".to_string(), rgb_jpg.clone());
    ext_budget.insert("b.jpg".to_string(), claim_4096);
    let doc_budget = json!({
        "asset": { "version": "2.0" },
        "images": [
            { "uri": "a.jpg", "mimeType": "image/jpeg" },
            { "uri": "b.jpg", "mimeType": "image/jpeg" }
        ]
    });
    let err = assert_asset_err(
        load_gltf_bytes(&serde_json::to_vec(&doc_budget).unwrap(), &ext_budget, &cfg),
        "cumulative MAX_DECOMPRESSED_IMAGE_BYTES pre-alloc check",
    );
    assert!(
        err.message.contains(&format!(
            "MAX_DECOMPRESSED_IMAGE_BYTES={}",
            MAX_DECOMPRESSED_IMAGE_BYTES - 64
        )),
        "expected remaining decompressed byte bound in error, got: {}",
        err.message
    );

    // 5. Unsupported JPEG precision & coding modes: 12-bit, DNL height=0, Lossless SOF3,
    //    Hierarchical SOF5, Arithmetic SOF9/SOF10, and DAC marker.
    let mut sof12 = rgb_jpg.clone();
    let sof_pos = sof12.windows(2).position(|w| w == [0xFF, 0xC0]).unwrap();
    sof12[sof_pos + 4] = 12; // precision = 12
    assert_asset_err(decode_single_jpeg_glb(&sof12, &cfg), "12-bit JPEG");

    let mut dnl_zero_h = rgb_jpg.clone();
    dnl_zero_h[sof_pos + 5] = 0;
    dnl_zero_h[sof_pos + 6] = 0;
    assert_asset_err(
        decode_single_jpeg_glb(&dnl_zero_h, &cfg),
        "DNL height=0 JPEG",
    );

    for &(label, marker) in &[
        ("Lossless SOF3", 0xC3u8),
        ("Hierarchical SOF5", 0xC5u8),
        ("Arithmetic SOF9", 0xC9u8),
        ("Progressive Arithmetic SOF10", 0xCAu8),
    ] {
        let mut mutated = rgb_jpg.clone();
        mutated[sof_pos + 1] = marker;
        assert_asset_err(decode_single_jpeg_glb(&mutated, &cfg), label);
    }

    let dac_stream = [0xFF, 0xD8, 0xFF, 0xCC, 0x00, 0x04, 0x00, 0x05, 0xFF, 0xD9];
    assert_asset_err(decode_single_jpeg_glb(&dac_stream, &cfg), "DAC marker");

    // 6. MIME type vs magic-byte mismatches (no format confusion).
    let minimal_png_header = [137u8, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 0];
    // PNG magic with image/jpeg mimeType -> rejected
    assert_asset_err(
        decode_single_jpeg_glb(&minimal_png_header, &cfg),
        "PNG bytes declared as image/jpeg",
    );
    // JPEG magic with image/png mimeType -> rejected
    let doc_png_with_jpg = json!({
        "asset": { "version": "2.0" },
        "buffers": [{ "byteLength": rgb_jpg.len() }],
        "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": rgb_jpg.len() }],
        "images": [{ "bufferView": 0, "mimeType": "image/png" }]
    });
    assert_asset_err(
        load_glb_bytes(&build_glb(&doc_png_with_jpg, &rgb_jpg), &cfg),
        "JPEG bytes declared as image/png",
    );
    // Conflicting mimeType and data: URI media type -> rejected
    let doc_conflict = json!({
        "asset": { "version": "2.0" },
        "images": [{
            "mimeType": "image/png",
            "uri": format!("data:image/jpeg;base64,{}", encode_base64(&rgb_jpg))
        }]
    });
    assert_asset_err(
        load_gltf_bytes(&serde_json::to_vec(&doc_conflict).unwrap(), &empty, &cfg),
        "conflicting mimeType and data URI media type",
    );

    // 7. Truncated entropy stream, missing EOI, corrupted restart marker, bad Huffman table,
    //    and missing scan before EOI.
    let truncated = &rgb_jpg[..rgb_jpg.len() - 10];
    assert_asset_err(decode_single_jpeg_glb(truncated, &cfg), "truncated JPEG");

    let missing_eoi = &rgb_jpg[..rgb_jpg.len() - 2];
    assert_asset_err(
        decode_single_jpeg_glb(missing_eoi, &cfg),
        "JPEG missing EOI",
    );

    let mut bad_rst = decode_hex(RST_444_32X16_HEX);
    let rst0_pos = bad_rst
        .windows(2)
        .position(|w| w == [0xFF, 0xD0])
        .expect("RST0 marker");
    bad_rst[rst0_pos + 1] = 0xD1; // Expected RST0, mutated to RST1
    assert_asset_err(
        decode_single_jpeg_glb(&bad_rst, &cfg),
        "mismatched RST marker",
    );

    // Corrupt DHT with 3 codes of bit-length 1 (overflows 2^1 = 2 code space).
    let bad_huff = [
        0xFF, 0xD8, 0xFF, 0xC4, 0x00, 0x16, 0x00, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 1, 2, 0xFF, 0xD9,
    ];
    assert_asset_err(
        decode_single_jpeg_glb(&bad_huff, &cfg),
        "Huffman code overflow",
    );

    // SOF0 followed immediately by EOI with zero SOS scans.
    let no_scan = [
        0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x0B, 8, 0, 4, 0, 4, 1, 1, 0x11, 0, 0xFF, 0xD9,
    ];
    assert_asset_err(decode_single_jpeg_glb(&no_scan, &cfg), "SOF without SOS");

    // 8. `max_bytes` enforced on external JPEG URI and `data:image/jpeg;base64,...` URI.
    let mut ext_small = BTreeMap::new();
    ext_small.insert("tex.jpg".to_string(), rgb_jpg.clone());
    let doc_ext =
        br#"{"asset":{"version":"2.0"},"images":[{"uri":"tex.jpg","mimeType":"image/jpeg"}]}"#;
    assert_asset_err(
        load_gltf_bytes(
            doc_ext,
            &ext_small,
            &GltfImportConfig {
                max_bytes: 200,
                ..Default::default()
            },
        ),
        "external JPEG exceeds max_bytes",
    );
    let doc_data_big = json!({
        "asset": { "version": "2.0" },
        "images": [{ "uri": format!("data:image/jpeg;base64,{}", encode_base64(&rgb_jpg)) }]
    });
    assert_asset_err(
        load_gltf_bytes(
            &serde_json::to_vec(&doc_data_big).unwrap(),
            &empty,
            &GltfImportConfig {
                max_bytes: 300,
                ..Default::default()
            },
        ),
        "data:image/jpeg URI exceeds max_bytes",
    );
}

/// Minimal bit-writer for synthesizing exact ITU-T T.81 protocol edge-case bitstreams.
struct BitWriter {
    bytes: Vec<u8>,
    cur: u8,
    bits: u8,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            cur: 0,
            bits: 0,
        }
    }

    fn write_bits(&mut self, val: u32, n: u8) {
        for i in (0..n).rev() {
            self.cur = (self.cur << 1) | (((val >> i) & 1) as u8);
            self.bits += 1;
            if self.bits == 8 {
                let b = self.cur;
                self.bytes.push(b);
                if b == 0xFF {
                    self.bytes.push(0x00); // ITU-T T.81 byte stuffing
                }
                self.cur = 0;
                self.bits = 0;
            }
        }
    }

    fn flush_ones(&mut self) {
        if self.bits > 0 {
            let rem = 8 - self.bits;
            self.write_bits((1u32 << rem) - 1, rem);
        }
    }

    fn into_bytes(mut self) -> Vec<u8> {
        self.flush_ones();
        self.bytes
    }
}

fn push_segment(out: &mut Vec<u8>, marker: u8, payload: &[u8]) {
    out.push(0xFF);
    out.push(marker);
    let len = (payload.len() + 2) as u16;
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(payload);
}

fn dqt_unit(tq: u8) -> Vec<u8> {
    let mut p = vec![tq];
    p.extend_from_slice(&[1u8; 64]);
    p
}

/// Single-symbol Huffman table (bit length 1, code `0` -> `sym`).
fn dht_single(tc_th: u8, sym: u8) -> Vec<u8> {
    let mut p = vec![tc_th];
    p.push(1); // 1 code of length 1
    p.extend_from_slice(&[0u8; 15]);
    p.push(sym);
    p
}

/// Two-symbol Huffman table (bit length 1: code `0` -> `s0`, code `1` -> `s1`).
fn dht_pair(tc_th: u8, s0: u8, s1: u8) -> Vec<u8> {
    let mut p = vec![tc_th];
    p.push(2);
    p.extend_from_slice(&[0u8; 15]);
    p.push(s0);
    p.push(s1);
    p
}

#[test]
fn jpeg_protocol_edge_cases_slow_huff_rst_wrap_subsampling_noninterleaved_and_progressive_refine() {
    let cfg = GltfImportConfig::default();

    // 1. Huffman slow path: 16-bit all-ones code `0xFFFF` for DC symbol `s=1` (value +1 -> DC=1 -> ~128),
    //    using 15 1-bit-per-level dummy symbols (`0`, `10`, ..., `111111111111110`) plus two 16-bit
    //    codes (`0xFFFE` -> sym 0, `0xFFFF` -> sym 3 for DC diff +4 -> block pixel = 128 + 4/8 = 129,
    //    Wait: use sym 7 = +64 -> 128 + 64/8 = 136!).
    {
        let mut jpg = vec![0xFF, 0xD8];
        push_segment(&mut jpg, 0xDB, &dqt_unit(0));
        // SOF0 8x8 grayscale
        push_segment(&mut jpg, 0xC0, &[8, 0, 8, 0, 8, 1, 1, 0x11, 0]);
        // DC table 0: 1 code at each length 1..=15 (`0x00` dummy), 2 codes at length 16 (`0x00`, `0x07`)
        // Code for `0x07` is 16-bit `0xFFFF` (all ones)!
        let mut dc_dht = vec![0x00];
        dc_dht.extend_from_slice(&[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2]);
        dc_dht.extend_from_slice(&[0u8; 16]);
        dc_dht.push(7); // code 0xFFFF -> category 7
        push_segment(&mut jpg, 0xC4, &dc_dht);
        // AC table 0: code `0` -> EOB (`0x00`)
        push_segment(&mut jpg, 0xC4, &dht_single(0x10, 0x00));
        // SOS
        push_segment(&mut jpg, 0xDA, &[1, 1, 0x00, 0, 63, 0]);
        let mut bw = BitWriter::new();
        bw.write_bits(0xFFFF, 16); // slow-path 16-bit all-ones code -> sym 7
        bw.write_bits(0b100_0000, 7); // +64 -> DC = 64 -> 64/8 + 128 = 136
        bw.write_bits(0, 1); // AC EOB
        jpg.extend_from_slice(&bw.into_bytes());
        jpg.extend_from_slice(&[0xFF, 0xD9]);

        let tex = decode_single_jpeg_glb(&jpg, &cfg).expect("16-bit all-ones Huffman slow path");
        assert_eq!((tex.width(), tex.height()), (8, 8));
        assert_eq!(tex.rgba()[0], 136);
        assert_eq!(tex.rgba()[3], 255);
    }

    // 2. RST7 -> RST0 wraparound: 80x8 grayscale (10 MCUs), DRI=1 -> 9 restart markers RST0..RST7, RST0.
    {
        let mut jpg = vec![0xFF, 0xD8];
        push_segment(&mut jpg, 0xDB, &dqt_unit(0));
        push_segment(&mut jpg, 0xC0, &[8, 0, 8, 0, 80, 1, 1, 0x11, 0]);
        push_segment(&mut jpg, 0xC4, &dht_pair(0x00, 0x00, 0x07)); // DC: 0 -> s=0, 1 -> s=7
        push_segment(&mut jpg, 0xC4, &dht_single(0x10, 0x00)); // AC: 0 -> EOB
        push_segment(&mut jpg, 0xDD, &[0, 1]); // DRI = 1 MCU
        push_segment(&mut jpg, 0xDA, &[1, 1, 0x00, 0, 63, 0]);
        for mcu in 0..10u8 {
            let mut bw = BitWriter::new();
            if mcu == 9 {
                // After RST0 wraparound, dc_pred must have reset to 0 -> +64 => 136!
                bw.write_bits(1, 1); // sym 7
                bw.write_bits(0b100_0000, 7); // +64
            } else {
                bw.write_bits(0, 1); // DC diff = 0 -> 128
            }
            bw.write_bits(0, 1); // AC EOB
            jpg.extend_from_slice(&bw.into_bytes());
            if mcu < 9 {
                jpg.push(0xFF);
                jpg.push(0xD0 + (mcu & 7));
            }
        }
        jpg.extend_from_slice(&[0xFF, 0xD9]);

        let tex = decode_single_jpeg_glb(&jpg, &cfg).expect("RST7->RST0 wraparound");
        assert_eq!((tex.width(), tex.height()), (80, 8));
        assert_eq!(tex.rgba()[0], 128);
        assert_eq!(tex.rgba()[72 * 4], 136);
    }

    // 3. 4:1:1 (`h=4,v=1`) and 4:4:0 (`h=1,v=2`) subsampling (3-component YCbCr).
    for &(label, hv_y, w, h, y_blocks) in &[
        ("4:1:1", 0x41u8, 32u16, 8u16, 4usize),
        ("4:4:0", 0x12u8, 8u16, 16u16, 2usize),
    ] {
        let mut jpg = vec![0xFF, 0xD8];
        push_segment(&mut jpg, 0xDB, &dqt_unit(0));
        push_segment(
            &mut jpg,
            0xC0,
            &[
                8,
                (h >> 8) as u8,
                h as u8,
                (w >> 8) as u8,
                w as u8,
                3,
                1,
                hv_y,
                0,
                2,
                0x11,
                0,
                3,
                0x11,
                0,
            ],
        );
        push_segment(&mut jpg, 0xC4, &dht_pair(0x00, 0x00, 0x08)); // DC: 0->s=0, 1->s=8
        push_segment(&mut jpg, 0xC4, &dht_single(0x10, 0x00)); // AC: 0->EOB
        push_segment(&mut jpg, 0xDA, &[3, 1, 0x00, 2, 0x00, 3, 0x00, 0, 63, 0]);
        let mut bw = BitWriter::new();
        // Y blocks: 0 -> 128
        for _ in 0..y_blocks {
            bw.write_bits(0, 1);
            bw.write_bits(0, 1);
        }
        // Cb block: 0 -> 128 (neutral)
        bw.write_bits(0, 1);
        bw.write_bits(0, 1);
        // Cr block: +128 -> Cr = 128 + 16 = 144 -> red shift!
        bw.write_bits(1, 1);
        bw.write_bits(0b1000_0000, 8); // +128
        bw.write_bits(0, 1);
        jpg.extend_from_slice(&bw.into_bytes());
        jpg.extend_from_slice(&[0xFF, 0xD9]);

        let tex = decode_single_jpeg_glb(&jpg, &cfg)
            .unwrap_or_else(|e| panic!("failed {label} subsampling: {e}"));
        assert_eq!((tex.width(), tex.height()), (u32::from(w), u32::from(h)));
        // Positive Cr pushes R > G and R > B uniformly across the image.
        let r = tex.rgba()[0];
        let g = tex.rgba()[1];
        let b = tex.rgba()[2];
        assert!(r > 145 && g < 125 && b == 128, "{label} rgb=({r},{g},{b})");
    }

    // 4. Non-interleaved 3-scan sequential SOF0 (one component per SOS).
    {
        let mut jpg = vec![0xFF, 0xD8];
        push_segment(&mut jpg, 0xDB, &dqt_unit(0));
        push_segment(
            &mut jpg,
            0xC0,
            &[8, 0, 8, 0, 8, 3, 1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0],
        );
        push_segment(&mut jpg, 0xC4, &dht_pair(0x00, 0x00, 0x08));
        push_segment(&mut jpg, 0xC4, &dht_single(0x10, 0x00));
        for &(cid, push_pos) in &[(1u8, false), (2u8, true), (3u8, false)] {
            push_segment(&mut jpg, 0xDA, &[1, cid, 0x00, 0, 63, 0]);
            let mut bw = BitWriter::new();
            if push_pos {
                bw.write_bits(1, 1);
                bw.write_bits(0b1000_0000, 8); // Cb = 144 -> blue shift!
            } else {
                bw.write_bits(0, 1);
            }
            bw.write_bits(0, 1);
            jpg.extend_from_slice(&bw.into_bytes());
        }
        jpg.extend_from_slice(&[0xFF, 0xD9]);

        let tex = decode_single_jpeg_glb(&jpg, &cfg).expect("non-interleaved 3-scan SOF0");
        assert!(tex.rgba()[2] > 150 && tex.rgba()[0] == 128);
    }

    // 5. Progressive SOF2 with negative DC refinement (`al=2 -> 1 -> 0` + `FF 00` stuffing)
    //    AND AC refinement with ZRL, pos/neg coeff refine, new nonzero, and EOBRUN across DRI.
    {
        let mut jpg = vec![0xFF, 0xD8];
        push_segment(&mut jpg, 0xDB, &dqt_unit(0));
        // 24x8 grayscale (3 blocks in 1 row) with DRI=2 (RST0 after block 1).
        push_segment(&mut jpg, 0xC2, &[8, 0, 8, 0, 24, 1, 1, 0x11, 0]);
        push_segment(&mut jpg, 0xDD, &[0, 2]);
        // DC table 0: `0` -> s=0, `1` -> s=8
        push_segment(&mut jpg, 0xC4, &dht_pair(0x00, 0x00, 0x08));
        // Scan 1: DC first (`ss=0,se=0,ah=0,al=2`), block 0 DC_raw=-128 -> -128<<2 = -512;
        //         block 1 diff=0 (-512); RST0; block 2 DC_raw=0 (0).
        push_segment(&mut jpg, 0xDA, &[1, 1, 0x00, 0, 0, 0x02]);
        {
            let mut bw = BitWriter::new();
            bw.write_bits(1, 1);
            bw.write_bits(0b0111_1111, 8); // receive_extend(8, 127) = -128
            bw.write_bits(0, 1); // block 1 diff = 0 -> -512
            jpg.extend_from_slice(&bw.into_bytes());
            jpg.extend_from_slice(&[0xFF, 0xD0]); // RST0
            let mut bw2 = BitWriter::new();
            bw2.write_bits(0, 1); // block 2 diff = 0 -> 0
            jpg.extend_from_slice(&bw2.into_bytes());
        }
        // Scan 2: DC refine (`ah=2, al=1`): block 0 bit=1 (-510), block 1 bit=0 (-512), RST0, block 2 bit=1 (+2)
        push_segment(&mut jpg, 0xDA, &[1, 1, 0x00, 0, 0, 0x21]);
        {
            let mut bw = BitWriter::new();
            bw.write_bits(1, 1);
            bw.write_bits(0, 1);
            jpg.extend_from_slice(&bw.into_bytes());
            jpg.extend_from_slice(&[0xFF, 0xD0]);
            let mut bw2 = BitWriter::new();
            bw2.write_bits(1, 1);
            jpg.extend_from_slice(&bw2.into_bytes());
        }
        // Scan 3: DC refine (`ah=1, al=0`): block 0 bit=1 (-509), block 1 bit=1 (-511), RST0, block 2 bit=0 (+2)
        push_segment(&mut jpg, 0xDA, &[1, 1, 0x00, 0, 0, 0x10]);
        {
            let mut bw = BitWriter::new();
            bw.write_bits(1, 1);
            bw.write_bits(1, 1);
            jpg.extend_from_slice(&bw.into_bytes());
            jpg.extend_from_slice(&[0xFF, 0xD0]);
            let mut bw2 = BitWriter::new();
            bw2.write_bits(0, 1);
            jpg.extend_from_slice(&bw2.into_bytes());
        }
        // AC table 0 for AC first (`ah=0,al=1`, `ss=1..=20`):
        //   0 -> EOB (0x00), 10 -> 0x01 (run 0, cat 1), 11 -> 0x10 (EOBRUN=2..3)
        let mut ac_first_dht = vec![0x10];
        ac_first_dht.extend_from_slice(&[1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        ac_first_dht.extend_from_slice(&[0x00, 0x01, 0x10]);
        push_segment(&mut jpg, 0xC4, &ac_first_dht);
        push_segment(&mut jpg, 0xDA, &[1, 1, 0x00, 1, 20, 0x01]);
        {
            // Block 0: coeff[1] = +2, coeff[2] = -2, EOB; Block 1: EOB; RST0; Block 2: EOBRUN=1 (0x00).
            let mut bw = BitWriter::new();
            bw.write_bits(0b10, 2);
            bw.write_bits(1, 1); // +1 << 1 = +2
            bw.write_bits(0b10, 2);
            bw.write_bits(0, 1); // -1 << 1 = -2
            bw.write_bits(0, 1); // EOB
            bw.write_bits(0, 1); // Block 1 EOB
            jpg.extend_from_slice(&bw.into_bytes());
            jpg.extend_from_slice(&[0xFF, 0xD0]);
            let mut bw2 = BitWriter::new();
            bw2.write_bits(0, 1); // Block 2 EOB
            jpg.extend_from_slice(&bw2.into_bytes());
        }
        // AC table 0 for AC refine (`ah=1,al=0`, `ss=1..=20`):
        //   0 -> EOB0 (0x00), 10 -> ZRL (0xF0), 110 -> 0x01 (new nonzero), 111 -> EOBRUN1 (0x10)
        let mut ac_ref_dht = vec![0x10];
        ac_ref_dht.extend_from_slice(&[1, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        ac_ref_dht.extend_from_slice(&[0x00, 0xF0, 0x01, 0x10]);
        push_segment(&mut jpg, 0xC4, &ac_ref_dht);
        push_segment(&mut jpg, 0xDA, &[1, 1, 0x00, 1, 20, 0x10]);
        {
            // Block 0: ZRL (skips 16 zeros while refining coeff[1] +2->+3 and coeff[2] -2->-3),
            //          then new nonzero at k=19 (+1), then EOBRUN=2 spanning block 1!
            let mut bw = BitWriter::new();
            bw.write_bits(0b10, 2); // ZRL (0xF0)
            bw.write_bits(1, 1); // refine coeff[1]: +2 -> +3
            bw.write_bits(1, 1); // refine coeff[2]: -2 -> -3
            bw.write_bits(0b110, 3); // new nonzero (s=1, r=0) at k=19
            bw.write_bits(1, 1); // sign = +1
            bw.write_bits(0b111, 3); // EOBRUN (r=1)
            bw.write_bits(0, 1); // extra=0 => eobrun=2 (covers rest of block 0 AND all of block 1!)
            jpg.extend_from_slice(&bw.into_bytes());
            jpg.extend_from_slice(&[0xFF, 0xD0]); // RST0 resets eobrun
            let mut bw2 = BitWriter::new();
            bw2.write_bits(0, 1); // Block 2 EOB0
            jpg.extend_from_slice(&bw2.into_bytes());
        }
        jpg.extend_from_slice(&[0xFF, 0xD9]);

        let tex = decode_single_jpeg_glb(&jpg, &cfg)
            .expect("progressive negative DC + AC refine ZRL/EOBRUN/DRI");
        assert_eq!((tex.width(), tex.height()), (24, 8));
        // Block 0 has DC = -509 (~64 base) + small AC variation; Block 1 has flat DC = -511 => 128 + round(-511/8) = 64;
        // Block 2 has flat DC = +2 => 128!
        assert_eq!(tex.rgba()[8 * 4], 64);
        assert_eq!(tex.rgba()[16 * 4], 128);
        assert!(tex.rgba()[0] != 64 || tex.rgba()[7 * 4] != 64);
    }
}

#[test]
fn jpeg_p1_p2_adversarial_regressions_progressive_state_trailing_bytes_dqt_and_markers() {
    let cfg = GltfImportConfig::default();

    // Helper: minimal valid progressive grayscale 8x8 header (DQT + SOF2 + DC/AC DHTs).
    let prog_header = || -> Vec<u8> {
        let mut jpg = vec![0xFF, 0xD8];
        push_segment(&mut jpg, 0xDB, &dqt_unit(0));
        push_segment(&mut jpg, 0xC2, &[8, 0, 8, 0, 8, 1, 1, 0x11, 0]);
        push_segment(&mut jpg, 0xC4, &dht_single(0x00, 0x00));
        push_segment(&mut jpg, 0xC4, &dht_single(0x10, 0x00));
        jpg
    };

    let assert_err_contains =
        |res: Result<scrim_render_ir::TextureData, Error>, ctx: &str, expected_substr: &str| {
            let err = assert_asset_err(res, ctx);
            assert!(
                err.message.contains(expected_substr),
                "{ctx}: expected diagnostic containing `{expected_substr}`, got: {}",
                err.message
            );
        };

    // P1-2a: Progressive skipped bit-plane (`ah=0,al=2` -> `ah=1,al=0`, skipping bit 1).
    {
        let mut jpg = prog_header();
        push_segment(&mut jpg, 0xDA, &[1, 1, 0x00, 0, 0, 0x02]);
        jpg.push(0x00);
        push_segment(&mut jpg, 0xDA, &[1, 1, 0x00, 0, 0, 0x10]);
        jpg.push(0x00);
        jpg.extend_from_slice(&[0xFF, 0xD9]);
        assert_err_contains(
            decode_single_jpeg_glb(&jpg, &cfg),
            "progressive skipped DC bit-plane",
            "bit-plane transition",
        );
    }

    // P1-2b: Progressive duplicate DC first scan (`ah=0,al=0` twice).
    {
        let mut jpg = prog_header();
        push_segment(&mut jpg, 0xDA, &[1, 1, 0x00, 0, 0, 0x00]);
        jpg.push(0x00);
        push_segment(&mut jpg, 0xDA, &[1, 1, 0x00, 0, 0, 0x00]);
        jpg.push(0x00);
        jpg.extend_from_slice(&[0xFF, 0xD9]);
        assert_err_contains(
            decode_single_jpeg_glb(&jpg, &cfg),
            "progressive duplicate DC first scan",
            "duplicate or overlapping progressive JPEG first scan",
        );
    }

    // P1-2c: Progressive overlapping AC spectral bands (`1..=10` then `5..=15`).
    {
        let mut jpg = prog_header();
        push_segment(&mut jpg, 0xDA, &[1, 1, 0x00, 0, 0, 0x00]);
        jpg.push(0x00);
        push_segment(&mut jpg, 0xDA, &[1, 1, 0x00, 1, 10, 0x00]);
        jpg.push(0x00);
        push_segment(&mut jpg, 0xDA, &[1, 1, 0x00, 5, 15, 0x00]);
        jpg.push(0x00);
        jpg.extend_from_slice(&[0xFF, 0xD9]);
        assert_err_contains(
            decode_single_jpeg_glb(&jpg, &cfg),
            "progressive overlapping AC bands",
            "duplicate or overlapping progressive JPEG first scan",
        );
    }

    // P1-2d: Progressive duplicate AC refinement scan (`ah=1,al=0` twice).
    {
        let mut jpg = prog_header();
        push_segment(&mut jpg, 0xDA, &[1, 1, 0x00, 0, 0, 0x00]);
        jpg.push(0x00);
        push_segment(&mut jpg, 0xDA, &[1, 1, 0x00, 1, 5, 0x01]);
        jpg.push(0x00);
        push_segment(&mut jpg, 0xDA, &[1, 1, 0x00, 1, 5, 0x10]);
        jpg.push(0x00);
        push_segment(&mut jpg, 0xDA, &[1, 1, 0x00, 1, 5, 0x10]);
        jpg.push(0x00);
        jpg.extend_from_slice(&[0xFF, 0xD9]);
        assert_err_contains(
            decode_single_jpeg_glb(&jpg, &cfg),
            "progressive duplicate AC refinement scan",
            "bit-plane transition",
        );
    }

    // P1-3: Trailing unread garbage bytes (1–4 bytes) before EOI and before next SOS.
    {
        let mut jpg = vec![0xFF, 0xD8];
        push_segment(&mut jpg, 0xDB, &dqt_unit(0));
        push_segment(&mut jpg, 0xC0, &[8, 0, 8, 0, 8, 1, 1, 0x11, 0]);
        push_segment(&mut jpg, 0xC4, &dht_single(0x00, 0x00));
        push_segment(&mut jpg, 0xC4, &dht_single(0x10, 0x00));
        push_segment(&mut jpg, 0xDA, &[1, 1, 0x00, 0, 63, 0]);
        jpg.extend_from_slice(&[0x00, 0xDE, 0xAD, 0xBE, 0xEF, 0xFF, 0xD9]);
        assert_err_contains(
            decode_single_jpeg_glb(&jpg, &cfg),
            "4 trailing garbage bytes before EOI",
            "unread trailing entropy bytes",
        );
    }
    {
        let mut jpg = prog_header();
        push_segment(&mut jpg, 0xDA, &[1, 1, 0x00, 0, 0, 0x00]);
        jpg.extend_from_slice(&[0x00, 0xAA, 0xBB]);
        push_segment(&mut jpg, 0xDA, &[1, 1, 0x00, 1, 63, 0x00]);
        jpg.push(0x00);
        jpg.extend_from_slice(&[0xFF, 0xD9]);
        assert_err_contains(
            decode_single_jpeg_glb(&jpg, &cfg),
            "2 trailing garbage bytes before next progressive SOS",
            "unread trailing entropy bytes",
        );
    }

    // P2-1: SOF2 4096x4096 without SOS fails cleanly without allocating 96 MiB (deferred SOS alloc;
    //       progressive `coeff_budget` is tested directly in `jpeg::tests::progressive_coeff_budget_rejects_before_allocation`).
    {
        let mut no_sos_4k = vec![0xFF, 0xD8];
        push_segment(
            &mut no_sos_4k,
            0xC2,
            &[
                8, 0x10, 0x00, 0x10, 0x00, 3, 1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0,
            ],
        );
        no_sos_4k.extend_from_slice(&[0xFF, 0xD9]);
        assert_err_contains(
            decode_single_jpeg_glb(&no_sos_4k, &cfg),
            "SOF2 4096x4096 with zero SOS",
            "missing image scan data",
        );
    }

    // P2-2: Zero DQT entry rejected, and 16-bit DQT (Pq=1) rejected in SOF0, SOF1, and SOF2.
    {
        let mut jpg = vec![0xFF, 0xD8];
        let mut bad_dqt = vec![0x00];
        bad_dqt.extend_from_slice(&[0u8; 64]);
        push_segment(&mut jpg, 0xDB, &bad_dqt);
        jpg.extend_from_slice(&[0xFF, 0xD9]);
        assert_err_contains(
            decode_single_jpeg_glb(&jpg, &cfg),
            "zero DQT entry",
            "entry[0]=0",
        );

        for &(label, sof) in &[
            ("16-bit DQT in SOF0", 0xC0u8),
            ("16-bit DQT in SOF1", 0xC1u8),
            ("16-bit DQT in SOF2", 0xC2u8),
        ] {
            let mut j = vec![0xFF, 0xD8];
            let mut dqt16 = vec![0x10]; // Pq=1, Tq=0
            for _ in 0..64 {
                dqt16.extend_from_slice(&1u16.to_be_bytes());
            }
            push_segment(&mut j, 0xDB, &dqt16);
            push_segment(&mut j, sof, &[8, 0, 8, 0, 8, 1, 1, 0x11, 0]);
            push_segment(&mut j, 0xC4, &dht_single(0x00, 0x00));
            push_segment(&mut j, 0xC4, &dht_single(0x10, 0x00));
            let se = if sof == 0xC2 { 0 } else { 63 };
            push_segment(&mut j, 0xDA, &[1, 1, 0x00, 0, se, 0]);
            j.push(0x00);
            j.extend_from_slice(&[0xFF, 0xD9]);
            assert_err_contains(
                decode_single_jpeg_glb(&j, &cfg),
                label,
                "16-bit JPEG quantization table",
            );
        }
    }

    // P2-3: Reserved/hierarchical markers (0xC8 JPG, 0xDE DHP, 0xDF EXP, 0x02 reserved) and
    //       invalid Adobe APP14 transform=2 on 3-component JPEG rejected cleanly.
    for &(label, marker) in &[
        ("JPG marker 0xC8", 0xC8u8),
        ("DHP marker 0xDE", 0xDEu8),
        ("EXP marker 0xDF", 0xDFu8),
        ("reserved marker 0x02", 0x02u8),
    ] {
        let mut jpg = vec![0xFF, 0xD8];
        push_segment(&mut jpg, marker, &[0, 0]);
        jpg.extend_from_slice(&[0xFF, 0xD9]);
        assert_err_contains(
            decode_single_jpeg_glb(&jpg, &cfg),
            label,
            "unsupported or reserved JPEG marker",
        );
    }

    let mut bad_app14 = decode_hex(TINY_4X4_RGB_HEX);
    let app14_ycck: [u8; 16] = [
        0xFF, 0xEE, 0x00, 0x0E, b'A', b'd', b'o', b'b', b'e', 0x00, 0x64, 0x00, 0x00, 0x00, 0x00,
        0x02, // transform = 2 (YCCK) invalid for 3-component JPEG
    ];
    bad_app14.splice(2..2, app14_ycck);
    assert_err_contains(
        decode_single_jpeg_glb(&bad_app14, &cfg),
        "Adobe APP14 transform=2 on 3-component JPEG",
        "unsupported Adobe APP14 color transform 2",
    );

    // P2-4: Scan-bomb (> MAX_SCANS = 64 valid disjoint scans) genuinely trips MAX_SCANS.
    {
        let mut jpg = prog_header();
        // Scan 1: DC first (ah=0, al=1); Scan 2: DC refine (ah=1, al=0) -> 2 valid scans.
        push_segment(&mut jpg, 0xDA, &[1, 1, 0x00, 0, 0, 0x01]);
        jpg.push(0x00);
        push_segment(&mut jpg, 0xDA, &[1, 1, 0x00, 0, 0, 0x10]);
        jpg.push(0x00);
        // Scans 3..=64: 62 valid disjoint single-coeff AC first scans (`k = 1..=62`).
        for k in 1..=62u8 {
            push_segment(&mut jpg, 0xDA, &[1, 1, 0x00, k, k, 0x00]);
            jpg.push(0x00);
        }
        // First confirm 64 valid scans SUCCEED cleanly!
        let mut ok_64 = jpg.clone();
        ok_64.extend_from_slice(&[0xFF, 0xD9]);
        decode_single_jpeg_glb(&ok_64, &cfg).expect("exactly 64 valid progressive scans succeed");

        // Scan 65 (`k = 63`): must trip `MAX_SCANS=64`!
        push_segment(&mut jpg, 0xDA, &[1, 1, 0x00, 63, 63, 0x00]);
        jpg.push(0x00);
        jpg.extend_from_slice(&[0xFF, 0xD9]);
        assert_err_contains(
            decode_single_jpeg_glb(&jpg, &cfg),
            "scan-bomb > MAX_SCANS",
            "MAX_SCANS=64",
        );
    }
}
