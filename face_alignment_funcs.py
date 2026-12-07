"""مولّد تلقائياً — مكتبة face_alignment لـ APL.

مكتبة face_alignment للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية face_alignment، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

FACE_ALIGNMENT_FUNCS = {
    "فاك_اليجنمينت_ابي_فاك_اليجنمينت": "face_alignment.api.FaceAlignment",
    "فاك_اليجنمينت_ابي_فاك_اليجنمينت_جلب_لاندماركس": "face_alignment.api.FaceAlignment.get_landmarks",
    "فاك_اليجنمينت_ابي_فاك_اليجنمينت_جلب_لاندماركس_فروم_باتش": "face_alignment.api.FaceAlignment.get_landmarks_from_batch",
    "فاك_اليجنمينت_ابي_فاك_اليجنمينت_جلب_لاندماركس_فروم_ديريكتوري": "face_alignment.api.FaceAlignment.get_landmarks_from_directory",
    "فاك_اليجنمينت_ابي_فاك_اليجنمينت_جلب_لاندماركس_فروم_يماج": "face_alignment.api.FaceAlignment.get_landmarks_from_image",
    "فاك_اليجنمينت_ابي_لاندماركس_نوع": "face_alignment.api.LandmarksType",
    "فاك_اليجنمينت_ابي_نيتورك_حجم": "face_alignment.api.NetworkSize",
    "فاك_اليجنمينت_ديتيكتيون_بلازيفاك_بلازيفاك_ديتيكتور_بلاز_فاك_ديتيكتور": "face_alignment.detection.blazeface.blazeface_detector.BlazeFaceDetector",
    "فاك_اليجنمينت_ديتيكتيون_بلازيفاك_بلازيفاك_ديتيكتور_بلاز_فاك_ديتيكتور_ديتيكت_فروم_باتش": "face_alignment.detection.blazeface.blazeface_detector.BlazeFaceDetector.detect_from_batch",
    "فاك_اليجنمينت_ديتيكتيون_بلازيفاك_بلازيفاك_ديتيكتور_بلاز_فاك_ديتيكتور_ديتيكت_فروم_يماج": "face_alignment.detection.blazeface.blazeface_detector.BlazeFaceDetector.detect_from_image",
    "فاك_اليجنمينت_ديتيكتيون_بلازيفاك_ديتيكت_باتش_ديتيكت": "face_alignment.detection.blazeface.detect.batch_detect",
    "فاك_اليجنمينت_ديتيكتيون_بلازيفاك_ديتيكت_ديتيكت": "face_alignment.detection.blazeface.detect.detect",
    "فاك_اليجنمينت_ديتيكتيون_بلازيفاك_ديتيكت_فليب_ديتيكت": "face_alignment.detection.blazeface.detect.flip_detect",
    "فاك_اليجنمينت_ديتيكتيون_بلازيفاك_نيت_بلازيفاك_بلاز_بلوك": "face_alignment.detection.blazeface.net_blazeface.BlazeBlock",
    "فاك_اليجنمينت_ديتيكتيون_بلازيفاك_نيت_بلازيفاك_بلاز_بلوك_فوروارد": "face_alignment.detection.blazeface.net_blazeface.BlazeBlock.forward",
    "فاك_اليجنمينت_ديتيكتيون_بلازيفاك_نيت_بلازيفاك_بلاز_فاك": "face_alignment.detection.blazeface.net_blazeface.BlazeFace",
    "فاك_اليجنمينت_ديتيكتيون_بلازيفاك_نيت_بلازيفاك_بلاز_فاك_بريديكت_عند_باتش": "face_alignment.detection.blazeface.net_blazeface.BlazeFace.predict_on_batch",
    "فاك_اليجنمينت_ديتيكتيون_بلازيفاك_نيت_بلازيفاك_بلاز_فاك_بريديكت_عند_يماج": "face_alignment.detection.blazeface.net_blazeface.BlazeFace.predict_on_image",
    "فاك_اليجنمينت_ديتيكتيون_بلازيفاك_نيت_بلازيفاك_بلاز_فاك_حمّل_انتشورس": "face_alignment.detection.blazeface.net_blazeface.BlazeFace.load_anchors",
    "فاك_اليجنمينت_ديتيكتيون_بلازيفاك_نيت_بلازيفاك_بلاز_فاك_حمّل_انتشورس_فروم_نبي": "face_alignment.detection.blazeface.net_blazeface.BlazeFace.load_anchors_from_npy",
    "فاك_اليجنمينت_ديتيكتيون_بلازيفاك_نيت_بلازيفاك_بلاز_فاك_حمّل_ويغتس": "face_alignment.detection.blazeface.net_blazeface.BlazeFace.load_weights",
    "فاك_اليجنمينت_ديتيكتيون_بلازيفاك_نيت_بلازيفاك_بلاز_فاك_فوروارد": "face_alignment.detection.blazeface.net_blazeface.BlazeFace.forward",
    "فاك_اليجنمينت_ديتيكتيون_بلازيفاك_نيت_بلازيفاك_جاكارد": "face_alignment.detection.blazeface.net_blazeface.jaccard",
    "فاك_اليجنمينت_ديتيكتيون_بلازيفاك_نيت_بلازيفاك_فينال_بلاز_بلوك": "face_alignment.detection.blazeface.net_blazeface.FinalBlazeBlock",
    "فاك_اليجنمينت_ديتيكتيون_بلازيفاك_نيت_بلازيفاك_فينال_بلاز_بلوك_فوروارد": "face_alignment.detection.blazeface.net_blazeface.FinalBlazeBlock.forward",
    "فاك_اليجنمينت_ديتيكتيون_بلازيفاك_نيت_بلازيفاك_وفيرلاب_سيميلاريتي": "face_alignment.detection.blazeface.net_blazeface.overlap_similarity",
    "فاك_اليجنمينت_ديتيكتيون_بلازيفاك_نيت_بلازيفاك_ينتيرسيكت": "face_alignment.detection.blazeface.net_blazeface.intersect",
    "فاك_اليجنمينت_ديتيكتيون_بلازيفاك_وتيلس_ريسيز_اند_كروب_باتش": "face_alignment.detection.blazeface.utils.resize_and_crop_batch",
    "فاك_اليجنمينت_ديتيكتيون_بلازيفاك_وتيلس_ريسيز_اند_كروب_يماج": "face_alignment.detection.blazeface.utils.resize_and_crop_image",
    "فاك_اليجنمينت_ديتيكتيون_بلازيفاك_وتيلس_يماج_ريسيز": "face_alignment.detection.blazeface.utils.image_resize",
    "فاك_اليجنمينت_ديتيكتيون_ريتينافاك_بريور_بوكس_بريور_بوكس": "face_alignment.detection.retinaface.prior_box.PriorBox",
    "فاك_اليجنمينت_ديتيكتيون_ريتينافاك_بريور_بوكس_بريور_بوكس_فوروارد": "face_alignment.detection.retinaface.prior_box.PriorBox.forward",
    "فاك_اليجنمينت_ديتيكتيون_ريتينافاك_بوكس_وتيلس_بي_كبو_نمس": "face_alignment.detection.retinaface.box_utils.py_cpu_nms",
    "فاك_اليجنمينت_ديتيكتيون_ريتينافاك_بوكس_وتيلس_ديكود": "face_alignment.detection.retinaface.box_utils.decode",
    "فاك_اليجنمينت_ديتيكتيون_ريتينافاك_ريتينافاك_ديتيكتور_ريتينا_فاك_ديتيكتور": "face_alignment.detection.retinaface.retinaface_detector.RetinaFaceDetector",
    "فاك_اليجنمينت_ديتيكتيون_ريتينافاك_ريتينافاك_ديتيكتور_ريتينا_فاك_ديتيكتور_ديتيكت_فروم_باتش": "face_alignment.detection.retinaface.retinaface_detector.RetinaFaceDetector.detect_from_batch",
    "فاك_اليجنمينت_ديتيكتيون_ريتينافاك_ريتينافاك_ديتيكتور_ريتينا_فاك_ديتيكتور_ديتيكت_فروم_يماج": "face_alignment.detection.retinaface.retinaface_detector.RetinaFaceDetector.detect_from_image",
    "فاك_اليجنمينت_ديتيكتيون_ريتينافاك_موبيلينيت_كونف_بن": "face_alignment.detection.retinaface.mobilenet.conv_bn",
    "فاك_اليجنمينت_ديتيكتيون_ريتينافاك_موبيلينيت_كونف_دو": "face_alignment.detection.retinaface.mobilenet.conv_dw",
    "فاك_اليجنمينت_ديتيكتيون_ريتينافاك_موبيلينيت_موبيل_نيت_V_1": "face_alignment.detection.retinaface.mobilenet.MobileNetV1",
    "فاك_اليجنمينت_ديتيكتيون_ريتينافاك_موبيلينيت_موبيل_نيت_V_1_فوروارد": "face_alignment.detection.retinaface.mobilenet.MobileNetV1.forward",
    "فاك_اليجنمينت_ديتيكتيون_ريتينافاك_نيت_ريتينافاك_FPN": "face_alignment.detection.retinaface.net_retinaface.FPN",
    "فاك_اليجنمينت_ديتيكتيون_ريتينافاك_نيت_ريتينافاك_FPN_فوروارد": "face_alignment.detection.retinaface.net_retinaface.FPN.forward",
    "فاك_اليجنمينت_ديتيكتيون_ريتينافاك_نيت_ريتينافاك_SSH": "face_alignment.detection.retinaface.net_retinaface.SSH",
    "فاك_اليجنمينت_ديتيكتيون_ريتينافاك_نيت_ريتينافاك_SSH_فوروارد": "face_alignment.detection.retinaface.net_retinaface.SSH.forward",
    "فاك_اليجنمينت_ديتيكتيون_ريتينافاك_نيت_ريتينافاك_بوكس_رأس": "face_alignment.detection.retinaface.net_retinaface.BboxHead",
    "فاك_اليجنمينت_ديتيكتيون_ريتينافاك_نيت_ريتينافاك_بوكس_رأس_فوروارد": "face_alignment.detection.retinaface.net_retinaface.BboxHead.forward",
    "فاك_اليجنمينت_ديتيكتيون_ريتينافاك_نيت_ريتينافاك_ريتينا_فاك": "face_alignment.detection.retinaface.net_retinaface.RetinaFace",
    "فاك_اليجنمينت_ديتيكتيون_ريتينافاك_نيت_ريتينافاك_ريتينا_فاك_فوروارد": "face_alignment.detection.retinaface.net_retinaface.RetinaFace.forward",
    "فاك_اليجنمينت_ديتيكتيون_ريتينافاك_نيت_ريتينافاك_كلاس_رأس": "face_alignment.detection.retinaface.net_retinaface.ClassHead",
    "فاك_اليجنمينت_ديتيكتيون_ريتينافاك_نيت_ريتينافاك_كلاس_رأس_فوروارد": "face_alignment.detection.retinaface.net_retinaface.ClassHead.forward",
    "فاك_اليجنمينت_ديتيكتيون_ريتينافاك_نيت_ريتينافاك_كونف_بن_1_كس_1": "face_alignment.detection.retinaface.net_retinaface.conv_bn1x1",
    "فاك_اليجنمينت_ديتيكتيون_ريتينافاك_نيت_ريتينافاك_كونف_بن_نو_ريلو": "face_alignment.detection.retinaface.net_retinaface.conv_bn_no_relu",
    "فاك_اليجنمينت_ديتيكتيون_ريتينافاك_نيت_ريتينافاك_لاندمارك_رأس": "face_alignment.detection.retinaface.net_retinaface.LandmarkHead",
    "فاك_اليجنمينت_ديتيكتيون_ريتينافاك_نيت_ريتينافاك_لاندمارك_رأس_فوروارد": "face_alignment.detection.retinaface.net_retinaface.LandmarkHead.forward",
    "فاك_اليجنمينت_ديتيكتيون_سفد_بوكس_ديكود": "face_alignment.detection.sfd.bbox.decode",
    "فاك_اليجنمينت_ديتيكتيون_سفد_بوكس_نمس": "face_alignment.detection.sfd.bbox.nms",
    "فاك_اليجنمينت_ديتيكتيون_سفد_بوكس_ينكود": "face_alignment.detection.sfd.bbox.encode",
    "فاك_اليجنمينت_ديتيكتيون_سفد_ديتيكت_باتش_ديتيكت": "face_alignment.detection.sfd.detect.batch_detect",
    "فاك_اليجنمينت_ديتيكتيون_سفد_ديتيكت_جلب_بريديكتيونس": "face_alignment.detection.sfd.detect.get_predictions",
    "فاك_اليجنمينت_ديتيكتيون_سفد_ديتيكت_ديتيكت": "face_alignment.detection.sfd.detect.detect",
    "فاك_اليجنمينت_ديتيكتيون_سفد_ديتيكت_فليب_ديتيكت": "face_alignment.detection.sfd.detect.flip_detect",
    "فاك_اليجنمينت_ديتيكتيون_سفد_سفد_ديتيكتور_SFD_ديتيكتور": "face_alignment.detection.sfd.sfd_detector.SFDDetector",
    "فاك_اليجنمينت_ديتيكتيون_سفد_سفد_ديتيكتور_SFD_ديتيكتور_ديتيكت_فروم_باتش": "face_alignment.detection.sfd.sfd_detector.SFDDetector.detect_from_batch",
    "فاك_اليجنمينت_ديتيكتيون_سفد_سفد_ديتيكتور_SFD_ديتيكتور_ديتيكت_فروم_يماج": "face_alignment.detection.sfd.sfd_detector.SFDDetector.detect_from_image",
    "فاك_اليجنمينت_ديتيكتيون_سفد_نيت_س_3_فد_L_2_نورم": "face_alignment.detection.sfd.net_s3fd.L2Norm",
    "فاك_اليجنمينت_ديتيكتيون_سفد_نيت_س_3_فد_L_2_نورم_فوروارد": "face_alignment.detection.sfd.net_s3fd.L2Norm.forward",
    "فاك_اليجنمينت_ديتيكتيون_سفد_نيت_س_3_فد_س_3_فد": "face_alignment.detection.sfd.net_s3fd.s3fd",
    "فاك_اليجنمينت_ديتيكتيون_سفد_نيت_س_3_فد_س_3_فد_فوروارد": "face_alignment.detection.sfd.net_s3fd.s3fd.forward",
    "فاك_اليجنمينت_ديتيكتيون_سكرفد_بوستبروسيس_جينيرات_انتشور_سينتيرس": "face_alignment.detection.scrfd.postprocess.generate_anchor_centers",
    "فاك_اليجنمينت_ديتيكتيون_سكرفد_بوستبروسيس_ديستانك_2_بوكس": "face_alignment.detection.scrfd.postprocess.distance2bbox",
    "فاك_اليجنمينت_ديتيكتيون_سكرفد_بوستبروسيس_نمس": "face_alignment.detection.scrfd.postprocess.nms",
    "فاك_اليجنمينت_ديتيكتيون_سكرفد_سكرفد_ديتيكتور_SCRFD_ديتيكتور": "face_alignment.detection.scrfd.scrfd_detector.SCRFDDetector",
    "فاك_اليجنمينت_ديتيكتيون_سكرفد_سكرفد_ديتيكتور_SCRFD_ديتيكتور_ديتيكت_فروم_باتش": "face_alignment.detection.scrfd.scrfd_detector.SCRFDDetector.detect_from_batch",
    "فاك_اليجنمينت_ديتيكتيون_سكرفد_سكرفد_ديتيكتور_SCRFD_ديتيكتور_ديتيكت_فروم_يماج": "face_alignment.detection.scrfd.scrfd_detector.SCRFDDetector.detect_from_image",
    "فاك_اليجنمينت_ديتيكتيون_فولدير_فولدير_ديتيكتور_فولدير_ديتيكتور": "face_alignment.detection.folder.folder_detector.FolderDetector",
    "فاك_اليجنمينت_ديتيكتيون_فولدير_فولدير_ديتيكتور_فولدير_ديتيكتور_ديتيكت_فروم_يماج": "face_alignment.detection.folder.folder_detector.FolderDetector.detect_from_image",
    "فاك_اليجنمينت_ديتيكتيون_كور_بتس_إلى_ب": "face_alignment.detection.core.pts_to_bb",
    "فاك_اليجنمينت_ديتيكتيون_كور_فاك_ديتيكتور": "face_alignment.detection.core.FaceDetector",
    "فاك_اليجنمينت_ديتيكتيون_كور_فاك_ديتيكتور_تينسور_ور_مسار_إلى_نداري": "face_alignment.detection.core.FaceDetector.tensor_or_path_to_ndarray",
    "فاك_اليجنمينت_ديتيكتيون_كور_فاك_ديتيكتور_ديتيكت_فروم_باتش": "face_alignment.detection.core.FaceDetector.detect_from_batch",
    "فاك_اليجنمينت_ديتيكتيون_كور_فاك_ديتيكتور_ديتيكت_فروم_ديريكتوري": "face_alignment.detection.core.FaceDetector.detect_from_directory",
    "فاك_اليجنمينت_ديتيكتيون_كور_فاك_ديتيكتور_ديتيكت_فروم_يماج": "face_alignment.detection.core.FaceDetector.detect_from_image",
    "فاك_اليجنمينت_ديتيكتيون_كور_فليب_ديتيكت": "face_alignment.detection.core.flip_detect",
    "فاك_اليجنمينت_ديتيكتيون_يونيت_يونيت_ديتيكتور_يو_نيت_ديتيكتور": "face_alignment.detection.yunet.yunet_detector.YuNetDetector",
    "فاك_اليجنمينت_ديتيكتيون_يونيت_يونيت_ديتيكتور_يو_نيت_ديتيكتور_ديتيكت_فروم_باتش": "face_alignment.detection.yunet.yunet_detector.YuNetDetector.detect_from_batch",
    "فاك_اليجنمينت_ديتيكتيون_يونيت_يونيت_ديتيكتور_يو_نيت_ديتيكتور_ديتيكت_فروم_يماج": "face_alignment.detection.yunet.yunet_detector.YuNetDetector.detect_from_image",
    "فاك_اليجنمينت_فولدير_بيانات_فولدير_بيانات": "face_alignment.folder_data.FolderData",
    "فاك_اليجنمينت_موديلس_ريسنيت_بوتلينيك": "face_alignment.models.resnet.Bottleneck",
    "فاك_اليجنمينت_موديلس_ريسنيت_بوتلينيك_فوروارد": "face_alignment.models.resnet.Bottleneck.forward",
    "فاك_اليجنمينت_موديلس_ريسنيت_ريس_نيت_ديبث": "face_alignment.models.resnet.ResNetDepth",
    "فاك_اليجنمينت_موديلس_ريسنيت_ريس_نيت_ديبث_فوروارد": "face_alignment.models.resnet.ResNetDepth.forward",
    "فاك_اليجنمينت_موديلس_فان_FAN": "face_alignment.models.fan.FAN",
    "فاك_اليجنمينت_موديلس_فان_FAN_فوروارد": "face_alignment.models.fan.FAN.forward",
    "فاك_اليجنمينت_موديلس_فان_ساعة_جلاس": "face_alignment.models.fan.HourGlass",
    "فاك_اليجنمينت_موديلس_فان_ساعة_جلاس_فوروارد": "face_alignment.models.fan.HourGlass.forward",
    "فاك_اليجنمينت_موديلس_فان_كونف_3_كس_3": "face_alignment.models.fan.conv3x3",
    "فاك_اليجنمينت_موديلس_فان_كونف_بلوك": "face_alignment.models.fan.ConvBlock",
    "فاك_اليجنمينت_موديلس_فان_كونف_بلوك_فوروارد": "face_alignment.models.fan.ConvBlock.forward",
    "فاك_اليجنمينت_وتيلس_إنشاء_باوندينج_بوكس": "face_alignment.utils.create_bounding_box",
    "فاك_اليجنمينت_وتيلس_إنشاء_تارجيت_هيتماب": "face_alignment.utils.create_target_heatmap",
    "فاك_اليجنمينت_وتيلس_ترانسفورم": "face_alignment.utils.transform",
    "فاك_اليجنمينت_وتيلس_جلب_بريدس_فرومهم": "face_alignment.utils.get_preds_fromhm",
    "فاك_اليجنمينت_وتيلس_جلب_يماج": "face_alignment.utils.get_image",
    "فاك_اليجنمينت_وتيلس_حمّل_ملف_فروم_ورل": "face_alignment.utils.load_file_from_url",
    "فاك_اليجنمينت_وتيلس_دراو_جاوسيان": "face_alignment.utils.draw_gaussian",
    "فاك_اليجنمينت_وتيلس_شوفل_لر": "face_alignment.utils.shuffle_lr",
    "فاك_اليجنمينت_وتيلس_فليب": "face_alignment.utils.flip",
    "فاك_اليجنمينت_وتيلس_كروب": "face_alignment.utils.crop",
}

FACE_ALIGNMENT_CONSTS = {
    "فاك_اليجنمينت_ابي_CROP_ريسولوتيون": "face_alignment.api.CROP_RESOLUTION",
    "فاك_اليجنمينت_ابي_NUM_لاندماركس": "face_alignment.api.NUM_LANDMARKS",
    "فاك_اليجنمينت_ابي_SCALE_عامل": "face_alignment.api.SCALE_FACTOR",
    "فاك_اليجنمينت_ابي_ريفيرينك_SCALE": "face_alignment.api.REFERENCE_SCALE",
    "فاك_اليجنمينت_ابي_سينتير_Y_وفسيت": "face_alignment.api.CENTER_Y_OFFSET",
    "فاك_اليجنمينت_ابي_كومبيل_CACHE_DIR": "face_alignment.api.COMPILE_CACHE_DIR",
    "فاك_اليجنمينت_ابي_لاندماركس_نوع_THREE_D": "face_alignment.api.LandmarksType.THREE_D",
    "فاك_اليجنمينت_ابي_لاندماركس_نوع_TWO_D": "face_alignment.api.LandmarksType.TWO_D",
    "فاك_اليجنمينت_ابي_لاندماركس_نوع_TWO_HALF_D": "face_alignment.api.LandmarksType.TWO_HALF_D",
    "فاك_اليجنمينت_ابي_نيتورك_حجم_LARGE": "face_alignment.api.NetworkSize.LARGE",
    "فاك_اليجنمينت_ابي_هيتماب_ريسولوتيون": "face_alignment.api.HEATMAP_RESOLUTION",
    "فاك_اليجنمينت_ديتيكتيون_كور_ريفيرينك_SCALE": "face_alignment.detection.core.REFERENCE_SCALE",
    "فاك_اليجنمينت_وتيلس_CROP_ريسولوتيون": "face_alignment.utils.CROP_RESOLUTION",
    "فاك_اليجنمينت_وتيلس_NUM_لاندماركس": "face_alignment.utils.NUM_LANDMARKS",
    "فاك_اليجنمينت_وتيلس_SCALE_عامل": "face_alignment.utils.SCALE_FACTOR",
    "فاك_اليجنمينت_وتيلس_ريفيرينك_SCALE": "face_alignment.utils.REFERENCE_SCALE",
    "فاك_اليجنمينت_وتيلس_سينتير_Y_وفسيت": "face_alignment.utils.CENTER_Y_OFFSET",
    "فاك_اليجنمينت_وتيلس_هيتماب_ريسولوتيون": "face_alignment.utils.HEATMAP_RESOLUTION",
}

IMPORT_MODULES = ['face_alignment', 'face_alignment.api', 'face_alignment.detection.blazeface.blazeface_detector', 'face_alignment.detection.blazeface.detect', 'face_alignment.detection.blazeface.net_blazeface', 'face_alignment.detection.blazeface.utils', 'face_alignment.detection.core', 'face_alignment.detection.folder.folder_detector', 'face_alignment.detection.retinaface.box_utils', 'face_alignment.detection.retinaface.mobilenet', 'face_alignment.detection.retinaface.net_retinaface', 'face_alignment.detection.retinaface.prior_box', 'face_alignment.detection.retinaface.retinaface_detector', 'face_alignment.detection.scrfd.postprocess', 'face_alignment.detection.scrfd.scrfd_detector', 'face_alignment.detection.sfd.bbox', 'face_alignment.detection.sfd.detect', 'face_alignment.detection.sfd.net_s3fd', 'face_alignment.detection.sfd.sfd_detector', 'face_alignment.detection.yunet.yunet_detector', 'face_alignment.folder_data', 'face_alignment.models.fan', 'face_alignment.models.resnet', 'face_alignment.utils']
IMPORT_CHECK = r"(?<![\w.])(?:face_alignment)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

FACE_ALIGNMENT_HELP = [
    "# face_alignment - مكتبة face_alignment للغة APL",
]

_FACE_ALIGNMENT_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _face_alignment_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in FACE_ALIGNMENT_CONSTS:
        return FACE_ALIGNMENT_CONSTS[word]
    if word in FACE_ALIGNMENT_FUNCS:
        return FACE_ALIGNMENT_FUNCS[word] + (open_paren or "")
    return match.group(0)


def FACE_ALIGNMENT_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _FACE_ALIGNMENT_TOKEN.sub(_face_alignment_replace, text)
