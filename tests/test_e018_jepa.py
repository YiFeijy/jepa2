"""E018 条件遮盖与原版对照的 CPU 检查，无需读取实验数据。"""
import copy
import unittest

import torch
import torch.nn.functional as F

from experiments.E018_jepa.model import Encoder, Predictor, ResponseModel
from experiments.E018_jepa.train import condition_masks, pretrain_loss


class MaskTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.student = Encoder()
        self.teacher = copy.deepcopy(self.student).requires_grad_(False).eval()
        self.fp = torch.rand(4, 3072)
        self.dose = torch.tensor([0.123457, 10., 10., 0.123457])
        self.y = torch.rand(4, 978)
        self.ids = torch.arange(978)
        self.hidden, self.visible = self.ids[::2], self.ids[1::2]
        self.masks = (torch.tensor([False, True, False, True]),
                      torch.tensor([False, False, True, True]))

    def losses(self, predictor, masks):
        return pretrain_loss(self.student, self.teacher, predictor, self.fp, self.dose,
                             self.y, self.visible, self.hidden, self.ids, masks)

    @torch.no_grad()
    def test_hidden_values_do_not_reach_student(self):
        drug, dose = self.masks
        fp2, dose2, y2 = self.fp.clone(), self.dose.clone(), self.y.clone()
        fp2[drug] += 1
        dose2[dose] *= 3
        y2[:, self.hidden] += 1
        before = self.student(self.fp, self.dose, self.y, self.visible, self.masks)
        after = self.student(fp2, dose2, y2, self.visible, self.masks)
        self.assertTrue(torch.equal(before, after))
        complete = self.student.conditions(self.fp, self.dose)
        masked = self.student.conditions(self.fp, self.dose, self.masks)
        self.assertTrue(torch.equal(complete[0], masked[0]))
        self.assertTrue(torch.equal(masked[3], torch.zeros_like(masked[3])))
        self.assertFalse(torch.equal(masked[1], self.student.conditions(self.fp, self.dose * 3, self.masks)[1]))
        self.assertFalse(torch.equal(masked[2], self.student.conditions(self.fp + 1, self.dose, self.masks)[2]))

    def test_teacher_targets_and_gradients(self):
        predictor = Predictor(True)
        gene, cond = self.losses(predictor, self.masks)
        with torch.no_grad():
            full = self.teacher(self.fp, self.dose, self.y, self.ids)
            target = F.layer_norm(full, (128,))
            context = self.student(self.fp, self.dose, self.y, self.visible, self.masks)
            pred = predictor(context, self.hidden)
            torch.testing.assert_close(gene, F.smooth_l1_loss(pred[:, :-4], target[:, self.hidden + 4]))
            torch.testing.assert_close(cond, F.smooth_l1_loss(pred[1:, -4:], target[1:, :4]))
        (gene + cond).backward()
        self.assertTrue(all(p.grad is None for p in self.teacher.parameters()))
        for layer in (self.student.drug[0], self.student.dose[0], predictor.condition_query):
            self.assertGreater(layer.weight.grad.norm().item(), 0)
        self.assertEqual(ResponseModel(self.student)(self.fp, self.dose).shape, (4, 978))

    @torch.no_grad()
    def test_no_masked_rows(self):
        cfg = dict(drug_mask_prob=0., dose_mask_prob=0.)
        masks = condition_masks(4, cfg, torch.Generator(), "cpu")
        gene, cond = self.losses(Predictor(True), masks)
        self.assertTrue(torch.isfinite(gene))
        self.assertEqual(cond.item(), 0.)

    @torch.no_grad()
    def test_original_expression_only_teacher(self):
        predictor = Predictor()
        gene, cond = self.losses(predictor, None)
        context = self.student(self.fp, self.dose, self.y, self.visible)
        full = self.teacher.layers(self.teacher.genes(self.y, self.ids))
        target = F.layer_norm(full, (128,))[:, self.hidden]
        self.assertTrue(torch.equal(gene, F.smooth_l1_loss(predictor(context, self.hidden), target)))
        self.assertEqual(cond.item(), 0.)
