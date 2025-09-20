"use client";

import {
  Accordion,
  AccordionContent,
  AccordionItem,
  AccordionTrigger,
} from "@/components/ui/accordion";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
  BarChart,
  Bar,
} from "recharts";

// Mock data - in a real app, this would come from props or an API
const trainingData = [
  { epoch: 1, acc: 0.85, loss: 0.38 },
  { epoch: 2, acc: 0.88, loss: 0.28 },
  { epoch: 3, acc: 0.90, loss: 0.22 },
  { epoch: 4, acc: 0.91, loss: 0.19 },
  { epoch: 5, acc: 0.92, loss: 0.17 },
  { epoch: 6, acc: 0.925, loss: 0.16 },
  { epoch: 7, acc: 0.93, loss: 0.15 },
];

const parameterData = [
    { name: 'Classical', parameters: 80000 },
    { name: 'Quantum-Hybrid', parameters: 8000 },
];

export const PerformanceCharts = () => {
  return (
    <Accordion type="single" collapsible className="w-full">
      <AccordionItem value="item-1">
        <AccordionTrigger>
          <h3>Training Performance Comparison</h3>
        </AccordionTrigger>
        <AccordionContent>
          <Card className="quantum-panel border-accent/30">
            <CardHeader>
              <CardTitle>Model Training Metrics</CardTitle>
            </CardHeader>
            <CardContent>
              <Tabs defaultValue="accuracy">
                <TabsList className="grid w-full grid-cols-3">
                  <TabsTrigger value="accuracy">Accuracy vs Epochs</TabsTrigger>
                  <TabsTrigger value="loss">Loss vs Epochs</TabsTrigger>
                  <TabsTrigger value="reduction">Parameter Reduction</TabsTrigger>
                </TabsList>
                <TabsContent value="accuracy" className="mt-4">
                  <ResponsiveContainer width="100%" height={300}>
                    <LineChart data={trainingData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(255, 255, 255, 0.2)" />
                      <XAxis dataKey="epoch" stroke="rgba(255, 255, 255, 0.7)" />
                      <YAxis stroke="rgba(255, 255, 255, 0.7)" />
                      <Tooltip contentStyle={{ backgroundColor: '#222', border: '1px solid #444' }} />
                      <Legend />
                      <Line type="monotone" dataKey="acc" stroke="#8884d8" name="Accuracy" />
                    </LineChart>
                  </ResponsiveContainer>
                </TabsContent>
                <TabsContent value="loss" className="mt-4">
                  <ResponsiveContainer width="100%" height={300}>
                    <LineChart data={trainingData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(255, 255, 255, 0.2)" />
                      <XAxis dataKey="epoch" stroke="rgba(255, 255, 255, 0.7)" />
                      <YAxis stroke="rgba(255, 255, 255, 0.7)" />
                      <Tooltip contentStyle={{ backgroundColor: '#222', border: '1px solid #444' }} />
                      <Legend />
                      <Line type="monotone" dataKey="loss" stroke="#82ca9d" name="Loss" />
                    </LineChart>
                  </ResponsiveContainer>
                </TabsContent>
                <TabsContent value="reduction" className="mt-4">
                <ResponsiveContainer width="100%" height={300}>
                    <BarChart data={parameterData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255, 255, 255, 0.2)" />
                    <XAxis dataKey="name" stroke="rgba(255, 255, 255, 0.7)" />
                    <YAxis stroke="rgba(255, 255, 255, 0.7)" />
                    <Tooltip contentStyle={{ backgroundColor: '#222', border: '1px solid #444' }} />
                    <Legend />
                    <Bar dataKey="parameters" fill="#FFC658" />
                    </BarChart>
                  </ResponsiveContainer>
                </TabsContent>
              </Tabs>
            </CardContent>
          </Card>
        </AccordionContent>
      </AccordionItem>
    </Accordion>
  );
};
